#!/usr/bin/env python3
"""Live HTTP benchmark, watchdog, A/B, and 6-gate qualification harness for Hy4-Flash.

Thin wrapper around scripts/bench_common.py (Python 3.12+ stdlib only) preserving
100% CLI and import compatibility.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import bench_common  # noqa: E402
from bench_common import (  # noqa: E402,F401
    DIMM_WARN_C,
    FILLER_WORDS,
    IDLE_UTIL_MAX_PCT,
    IDLE_VRAM_MAX_MIB,
    OPTANE_WARN_C,
    PROMPTS,
    RAM_CAP_GIB,
    VRAM_CAP_MIB,
    MemWatch,
    OpenAIClient,
    _ENV_VAR_RE,
    _eval_gpu_idle_readings,
    _find_ipmitool,
    _row_metric_value,
    _run_cmd,
    apply_final_health_checks,
    build_needle_document,
    check_gpu_idle,
    evaluate_ab,
    expand_template,
    export_to_frontier,
    graceful_stop_process,
    greedy_match_summary,
    hardware_snapshot,
    infer_engram_enabled,
    log,
    looping,
    metrics_delta,
    resolve_launch_config,
    scrape_metrics,
    show_ledger,
)

DEFAULT_LEDGER = "/tmp/tiberius_hy4_ledger.jsonl"


def salted_prompt(tag: str, idx: int) -> str:
    return f"[{tag}-{idx}] " + PROMPTS[idx % len(PROMPTS)]


def run_gates(
    client: Any,
    needle_contexts: list[int],
    run_anthropic: bool = True,
    skip_greedy: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    return bench_common.run_gates(
        client,
        needle_contexts=needle_contexts,
        run_anthropic=run_anthropic,
        skip_greedy=skip_greedy,
        run_radix=True,
        profile="hy4",
    )


def run_benchmark(cfg: dict[str, Any], ledger_path: Path) -> dict[str, Any]:
    name = cfg["name"]
    base_url = cfg.get("base_url", "http://127.0.0.1:8080")
    model = cfg.get("model", "hy4-flash")
    reps = int(cfg.get("reps", 6))
    concurrencies = [int(x) for x in cfg.get("concurrencies", [4, 8])]
    max_toks = int(cfg.get("max_decode_tokens", 128))
    temperature = float(cfg.get("temperature", 0.6))
    prefill_lengths = [int(x) for x in cfg.get("prefill_lengths", [4096, 32768])]
    needle_contexts = [int(x) for x in cfg.get("needle_contexts", [4096])]
    run_gate_flag = bool(cfg.get("run_gates", True))
    sustained_30s = bool(cfg.get("sustained_30s", False))

    if not cfg.get("attach") and not cfg.get("skip_idle_check"):
        idle, msg = check_gpu_idle()
        if not idle:
            raise SystemExit(f"Preflight GPU idle check failed: {msg}")

    proc: subprocess.Popen[Any] | None = None
    watch: MemWatch | None = None
    flags: list[str] = []
    vram_cap_mib = float(cfg.get("vram_cap_mib", VRAM_CAP_MIB))
    ram_cap_gib = float(cfg.get("ram_cap_gib", RAM_CAP_GIB))
    allow_missing_thermals = bool(cfg.get("offline") or cfg.get("dry_run") or cfg.get("allow_missing_thermals", False))
    launch_cmd: list[str] = []
    res: dict[str, Any] = {
        "name": name,
        "model": model,
        "base_url": base_url,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hw_start": hardware_snapshot(),
    }
    if cfg.get("track"):
        res["track"] = cfg["track"]

    def stop_proc() -> None:
        graceful_stop_process(proc)

    client = OpenAIClient(base_url, model, timeout=3600.0)
    log_fh = None
    m0: dict[str, float] = {}
    m1: dict[str, float] = {}
    t_m0: float | None = None
    t_m1: float | None = None
    try:
        if cfg.get("launch_cmd"):
            launch_cmd, env = resolve_launch_config(cfg)
            log_file = Path(expand_template(str(cfg.get("log_path", f"/tmp/ti_{name}.log")), env))
            log_fh = log_file.open("w", encoding="utf-8")
            t_start = time.monotonic()
            proc = subprocess.Popen(
                launch_cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            watch = MemWatch(
                proc.pid,
                stop_proc,
                vram_cap_mib=vram_cap_mib,
                ram_cap_gib=ram_cap_gib,
            )
            watch.start()
            deadline = t_start + float(cfg.get("health_timeout_s", 600))
            while not client.healthy()[0]:
                if proc.poll() is not None:
                    res.update(ok=False, error=f"server exited early with rc={proc.returncode}")
                    return _finalize(
                        res, flags, watch, ledger_path, proc, stop_proc, log_fh,
                        vram_cap_mib=vram_cap_mib, ram_cap_gib=ram_cap_gib,
                        allow_missing_thermals=allow_missing_thermals,
                    )
                if time.monotonic() > deadline or watch.tripped_reason:
                    res.update(ok=False, error=f"server startup timeout or cap: {watch.tripped_reason}")
                    return _finalize(
                        res, flags, watch, ledger_path, proc, stop_proc, log_fh,
                        vram_cap_mib=vram_cap_mib, ram_cap_gib=ram_cap_gib,
                        allow_missing_thermals=allow_missing_thermals,
                    )
                time.sleep(0.5)
            res["startup_s"] = round(time.monotonic() - t_start, 2)
            res["hw_start"] = hardware_snapshot(proc.pid)
            log(f"healthy in {res['startup_s']} s (pid={proc.pid})")
        else:
            if not client.healthy()[0]:
                raise SystemExit(f"Server not reachable at {base_url}")
            watch = MemWatch(None, lambda: None, vram_cap_mib=vram_cap_mib, ram_cap_gib=ram_cap_gib)
            watch.start()

        res["engram_enabled"] = infer_engram_enabled(cfg, launch_cmd)

        # Discard warm-up
        client.chat_stream([{"role": "user", "content": "Say hello."}], max_tokens=8, temperature=0.0)
        m0 = scrape_metrics(base_url)
        t_m0 = time.monotonic()

        # Short TTFT probe
        r_ttft = client.chat_stream(
            [{"role": "user", "content": "Reply with the single word: ready"}],
            max_tokens=8,
            temperature=0.0,
        )
        res["ttft_short_ms"] = round(r_ttft["ttft"] * 1000.0, 1)

        # c=1 decode (>= 6 reps; salted to avoid radix prefix cache hits when reps > len(PROMPTS))
        c1_rates: list[float] = []
        for i in range(reps):
            r = client.chat_stream(
                [{"role": "user", "content": salted_prompt("hy4-c1", i)}],
                max_tokens=max_toks,
                temperature=temperature,
                seed=42,
            )
            if r["completion_tokens"] is None:
                flags.append("MISSING_USAGE")
            if r["decode_tps"] is not None:
                c1_rates.append(round(r["decode_tps"], 2))
            if looping(r["text"]):
                flags.append("LOOP")
        res["c1_decode"] = round(statistics.median(c1_rates), 2) if c1_rates else None
        res["c1_all"] = c1_rates
        log("c1 median", res["c1_decode"], c1_rates)

        # Sustained 30s decode gate
        if sustained_30s:
            r30 = client.chat_stream(
                [
                    {
                        "role": "user",
                        "content": (
                            "Write a comprehensive technical monograph on distributed consensus algorithms "
                            "(Paxos, Raft, PBFT, Viewstamped Replication) with pseudocode and invariants."
                        ),
                    }
                ],
                max_tokens=1024,
                temperature=temperature,
                seed=42,
                extra={"reasoning_effort": "high"},
            )
            res["sustained_c1_decode"] = round(r30["decode_tps"], 2) if r30["decode_tps"] else None
            res["sustained_c1_tokens"] = r30["completion_tokens"]
            log("sustained c1", res["sustained_c1_decode"], "tok=", r30["completion_tokens"])

        # Concurrent c=4, c=8 (salted per slot to prevent c8 slots 6-7 colliding with 0-1)
        for n in concurrencies:
            if n <= 1:
                continue
            with ThreadPoolExecutor(max_workers=n) as ex:
                rs = list(
                    ex.map(
                        lambda idx: client.chat_stream(
                            [{"role": "user", "content": salted_prompt(f"hy4-c{n}", idx)}],
                            max_tokens=max_toks,
                            temperature=temperature,
                            seed=42,
                        ),
                        range(n),
                    )
                )
            tot_tok = sum((x["completion_tokens"] or 0) for x in rs)
            wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
            res[f"c{n}_aggregate"] = round(tot_tok / wall, 2) if wall > 0 else None
            res[f"c{n}_per_stream"] = [round(x["decode_tps"] or 0.0, 2) for x in rs]
            log(f"c{n} aggregate", res[f"c{n}_aggregate"], res[f"c{n}_per_stream"])

        # Cold prefill
        for L in prefill_lengths:
            prompt, _ = build_needle_document(L, seed=L)
            r_pf = client.chat_stream([{"role": "user", "content": prompt}], max_tokens=1, temperature=0.0)
            pt = r_pf["prompt_tokens"]
            tps = round(pt / r_pf["ttft"], 1) if pt and r_pf["ttft"] > 0 else None
            res[f"prefill_{L}"] = tps
            res[f"prefill_{L}_tokens"] = pt
            res[f"prefill_{L}_ttft_ms"] = round(r_pf["ttft"] * 1000.0, 1)
            log(f"prefill ~{L}: {tps} tok/s ({pt} tok, ttft={res[f'prefill_{L}_ttft_ms']} ms)")

        if run_gate_flag:
            gates, gate_flags = run_gates(
                client,
                needle_contexts=needle_contexts,
                run_anthropic=bool(cfg.get("run_anthropic", True)),
                skip_greedy=bool(cfg.get("skip_greedy", False)),
            )
            res["gates"] = gates
            flags.extend(gate_flags)

        m1 = scrape_metrics(base_url)
        t_m1 = time.monotonic()
    except Exception as exc:
        res.update(ok=False, error=repr(exc))
        flags.append("REQ_FAIL")

    elapsed_s = (t_m1 - t_m0) if (t_m0 is not None and t_m1 is not None and t_m1 > t_m0) else None
    return _finalize(
        res,
        flags,
        watch,
        ledger_path,
        proc,
        stop_proc,
        log_fh,
        vram_cap_mib=vram_cap_mib,
        ram_cap_gib=ram_cap_gib,
        allow_missing_thermals=allow_missing_thermals,
        m0=m0,
        m1=m1,
        elapsed_s=elapsed_s,
    )


def _finalize(
    res: dict[str, Any],
    flags: list[str],
    watch: MemWatch | None,
    ledger_path: Path,
    proc: subprocess.Popen[Any] | None,
    stop_proc: Any,
    log_fh: Any,
    vram_cap_mib: float = VRAM_CAP_MIB,
    ram_cap_gib: float = RAM_CAP_GIB,
    allow_missing_thermals: bool = False,
    m0: dict[str, float] | None = None,
    m1: dict[str, float] | None = None,
    elapsed_s: float | None = None,
) -> dict[str, Any]:
    pid = proc.pid if proc else None
    hw_end = hardware_snapshot(pid)
    hw_start = res.get("hw_start") if isinstance(res.get("hw_start"), dict) else {}
    if m0 or m1 or hw_end.get("numa"):
        res["metrics"] = metrics_delta(
            m0 or {},
            m1 or {},
            elapsed_s=elapsed_s,
            numa_start=hw_start.get("numa"),
            numa_end=hw_end.get("numa"),
        )
    if watch:
        watch.stop_ev.set()
        res["peak_vram_mib"] = round(watch.peak_vram_mib, 1)
        res["peak_anon_gib"] = round(watch.peak_anon_gib, 2)
        res["peak_sys_ram_gib"] = round(watch.peak_used_ram_gib, 2)
        res["peak_rss_gib"] = round(watch.peak_rss_gib, 2)
        if watch.tripped_reason:
            flags.append("MEM_CAP")
            res["mem_cap_reason"] = watch.tripped_reason
            res["ok"] = False
    stop_proc()
    if log_fh:
        log_fh.close()
    res["hw_end"] = hw_end
    apply_final_health_checks(
        res,
        flags,
        hw_end,
        vram_cap_mib=vram_cap_mib,
        ram_cap_gib=ram_cap_gib,
        allow_missing_thermals=allow_missing_thermals,
    )
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=2))
    return res


def _self_test() -> int:
    assert looping("alpha beta gamma delta epsilon zeta eta theta " * 20) is True
    assert looping(" ".join(f"w{i}" for i in range(120))) is False

    # GPU idle preflight checks (util < 5% and VRAM < 50 MiB, 0 compute apps)
    assert _eval_gpu_idle_readings("", "12, 0")[0] is True
    assert _eval_gpu_idle_readings("1234, ti-server, 20000", "12, 0")[0] is False
    assert _eval_gpu_idle_readings("", "50, 0")[0] is False
    assert _eval_gpu_idle_readings("", "12, 5")[0] is False

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        lp = tmp / "ledger.jsonl"
        lp.write_text(
            "\n".join(
                [
                    json.dumps({"name": "a", "ok": True, "c1_decode": 12.0, "c4_aggregate": 16.0, "c8_aggregate": 20.0, "prefill_4096": 450.0, "prefill_32000": 420.0}),
                    json.dumps({"name": "c", "ok": True, "c1_decode": 14.5, "c4_aggregate": 16.5, "c8_aggregate": 21.0, "prefill_4096": 460.0, "prefill_32000": 450.0}),
                    json.dumps({"name": "b", "ok": True, "c1_decode": 12.1, "c4_aggregate": 16.1, "c8_aggregate": 20.1, "prefill_4096": 452.0, "prefill_32000": 421.0}),
                    json.dumps({"name": "reg", "ok": True, "c1_decode": 14.5, "c4_aggregate": 14.0, "c8_aggregate": 21.0, "prefill_4096": 460.0, "prefill_32000": 450.0}),
                    json.dumps({"name": "bad_ctl", "ok": False, "c1_decode": 11.0, "c4_aggregate": 15.0, "c8_aggregate": 19.0, "prefill_4096": 440.0, "prefill_32000": 410.0}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        v = evaluate_ab(lp, "a", "c", "b", "c1_decode")
        assert v["accepted"] is True and not v["control_errors"], v
        v_score = evaluate_ab(lp, "a", "c", "b", "score", track="hy4-sq128-off")
        assert v_score["accepted"] is True and v_score["candidate"] > v_score["ctl_a"], v_score
        v_reg = evaluate_ab(lp, "a", "reg", "b", "c1_decode")
        assert v_reg["accepted"] is False and v_reg["regressions"], v_reg
        v_bad_ctl = evaluate_ab(lp, "bad_ctl", "c", "b", "c1_decode")
        assert v_bad_ctl["accepted"] is False and v_bad_ctl["control_errors"], v_bad_ctl
        assert show_ledger(lp) == 0

        dup_lp = tmp / "dup_ledger.jsonl"
        dup_lp.write_text(
            "\n".join(
                [
                    json.dumps({"name": "a", "ok": True, "c1_decode": 12.0}),
                    json.dumps({"name": "a", "ok": True, "c1_decode": 12.5}),
                    json.dumps({"name": "c", "ok": True, "c1_decode": 14.0}),
                    json.dumps({"name": "b", "ok": True, "c1_decode": 12.1}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        try:
            evaluate_ab(dup_lp, "a", "c", "b", "c1_decode")
            raise AssertionError("expected duplicate run name rejection")
        except ValueError as exc:
            assert "duplicate run name" in str(exc), str(exc)

        fake_bin = tmp / "target" / "release" / "ti-server"
        fake_bin.parent.mkdir(parents=True, exist_ok=True)
        fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
        cmd1, env1 = resolve_launch_config(
            {
                "launch_cmd": [
                    "ti-server",
                    "--strata",
                    "${TI_HY4_STRATA:-/optane-pool/models/hy4-flash/Hy4-Flash-SQ-96.strata}",
                    "--engram",
                    "${TI_HY4_ENGRAM:-/optane-pool/models/hy4-flash/Hy4-Flash-Engram-Q8.strata}",
                    "--port",
                    "${PORT:-8080}",
                ],
                "env": {"TI_CPU_SPIN_US": "2500", "OPT": "${UNSET_VAR:-}"},
            },
            environ={"PATH": "", "TI_HY4_STRATA": "/custom/sq96.strata"},
            repo_root=tmp,
        )
        assert cmd1 == [
            str(fake_bin),
            "--strata",
            "/custom/sq96.strata",
            "--engram",
            "/optane-pool/models/hy4-flash/Hy4-Flash-Engram-Q8.strata",
            "--port",
            "8080",
        ], cmd1
        assert env1["TI_CPU_SPIN_US"] == "2500" and "OPT" not in env1, env1
        cmd2, _ = resolve_launch_config(
            {"launch_cmd": ["ti-server", "--mock"]},
            environ={"TI_SERVER_BIN": "/custom/ti-server", "PATH": ""},
            repo_root=tmp,
        )
        assert cmd2[0] == "/custom/ti-server", cmd2

        fp = tmp / "FRONTIER.jsonl"
        entry = export_to_frontier(
            {
                "name": "self-test-hy4",
                "model": "hy4-flash",
                "ok": True,
                "c1_decode": 16.1,
                "c4_aggregate": 25.5,
                "c8_aggregate": 30.0,
                "prefill_4096": 520.0,
                "prefill_32000": 455.0,
                "peak_vram_mib": 21100.0,
                "peak_sys_ram_gib": 95.0,
                "hw_end": {"optane_max_media_c": 70.0, "optane_all_ok": True, "ddr4_dimm_max_c": 68.0},
            },
            frontier_path=fp,
            track="hy4-sq96-off",
            commit="deadbee",
            status="baseline",
            render_md=True,
        )
        assert entry["score"] > 20.0 and fp.is_file() and fp.with_suffix(".md").is_file()

        clean_res: dict[str, Any] = {"name": "ok-run", "peak_vram_mib": 21100.0, "gates": {"greedy_repeat": {"exact": True, "ratio": 1.0}}}
        assert (
            apply_final_health_checks(
                clean_res,
                [],
                {"gpu": {"vram_used_mib": 21320.0}, "optane_max_media_c": 65.0, "optane_all_ok": True, "ddr4_dimm_max_c": 64.0},
            )
            is True
        )
        assert clean_res["peak_vram_mib"] == 21320.0 and clean_res["ok"] is True and clean_res["flags"] == [], clean_res

        vram_res: dict[str, Any] = {"name": "vram-spike", "peak_vram_mib": 21100.0}
        assert (
            apply_final_health_checks(
                vram_res,
                [],
                {"gpu": {"vram_used_mib": 21580.0}, "optane_max_media_c": 62.0, "optane_all_ok": True, "ddr4_dimm_max_c": 60.0},
            )
            is False
        )
        assert vram_res["peak_vram_mib"] == 21580.0 and "VRAM_CAP_EXCEEDED" in vram_res["flags"], vram_res

        opt_temp_res: dict[str, Any] = {"name": "opt-hot", "peak_vram_mib": 21000.0}
        assert (
            apply_final_health_checks(
                opt_temp_res,
                [],
                {"optane_max_media_c": 78.0, "optane_all_ok": True, "ddr4_dimm_max_c": 60.0},
            )
            is False
        )
        assert any(f.startswith("THERMAL_OPTANE_") for f in opt_temp_res["flags"]), opt_temp_res

        opt_bad_res: dict[str, Any] = {"name": "opt-bad", "peak_vram_mib": 21000.0}
        assert (
            apply_final_health_checks(
                opt_bad_res,
                [],
                {"optane_max_media_c": 60.0, "optane_all_ok": False, "ddr4_dimm_max_c": 60.0},
            )
            is False
        )
        assert "OPTANE_HEALTH_FAIL" in opt_bad_res["flags"], opt_bad_res

        dimm_hot_res: dict[str, Any] = {"name": "dimm-hot", "peak_vram_mib": 21000.0}
        assert (
            apply_final_health_checks(
                dimm_hot_res,
                [],
                {"optane_max_media_c": 60.0, "optane_all_ok": True, "ddr4_dimm_max_c": 80.0},
            )
            is False
        )
        assert any(f.startswith("THERMAL_DIMM_") for f in dimm_hot_res["flags"]), dimm_hot_res

        err_res: dict[str, Any] = {"name": "early-err", "ok": False, "error": "startup failed"}
        assert apply_final_health_checks(err_res, [], {"gpu": {"vram_used_mib": 100.0}}) is False

        class _MockGateClient:
            def __init__(self, greedy_drift: bool = False, unseparated_reasoning: bool = False) -> None:
                self.greedy_drift = greedy_drift
                self.unseparated_reasoning = unseparated_reasoning
                self.greedy_calls = 0

            def healthy(self) -> tuple[bool, list[str]]:
                return True, ["hy4-flash"]

            def anthropic_stream(self, prompt: str, max_tokens: int = 32) -> dict[str, Any]:
                return {"ok": True, "events": ["message_start", "message_stop"], "text": "OK."}

            def chat_stream(
                self,
                messages: list[dict[str, Any]],
                max_tokens: int,
                temperature: float = 0.6,
                seed: int | None = 42,
                tools: list[dict[str, Any]] | None = None,
                extra: dict[str, Any] | None = None,
                timeout: float = 3600.0,
            ) -> dict[str, Any]:
                base = {
                    "ttft": 0.1,
                    "decode_tps": 30.0,
                    "completion_tokens": 16,
                    "prompt_tokens": 32,
                    "cached_tokens": 0,
                    "sse_chunks": 16,
                    "wall": 0.5,
                    "t0": 0.0,
                    "t_end": 0.5,
                    "finish_reason": "stop",
                    "content": "",
                    "reasoning": "",
                    "text": "",
                    "tool_calls": [],
                }
                last = str(messages[-1].get("content") or "")
                if "PONG" in last:
                    base.update(content="PONG", text="PONG")
                elif "17 * 24" in last:
                    if self.unseparated_reasoning:
                        base.update(reasoning="", content="408", text="408")
                    else:
                        base.update(reasoning="17*24=408", content="408", text="17*24=408408")
                elif tools is not None and len(messages) == 1:
                    base.update(
                        finish_reason="tool_calls",
                        tool_calls=[
                            {
                                "id": "call_0",
                                "type": "function",
                                "function": {"name": "lookup_secret", "arguments": '{"key":"alpha"}'},
                            }
                        ],
                    )
                elif tools is not None:
                    base.update(content="TIBERIUS-7741", text="TIBERIUS-7741")
                elif "Summarize in 1 sentence." in last:
                    base.update(cached_tokens=128, content="Summary.", text="Summary.")
                elif last == PROMPTS[0]:
                    self.greedy_calls += 1
                    txt = "class LRUCache: pass" if (not self.greedy_drift or self.greedy_calls == 1) else "class LRUCache: drift"
                    base.update(content=txt, text=txt)
                else:
                    base.update(content="ok", text="ok")
                return base

        g_ok, f_ok = run_gates(_MockGateClient(greedy_drift=False), needle_contexts=[], run_anthropic=True, skip_greedy=False)
        assert g_ok["greedy_repeat"]["exact"] is True and g_ok["reasoning"]["ok"] is True and f_ok == [], (g_ok, f_ok)
        ok_gate_res: dict[str, Any] = {"name": "gate-ok", "gates": g_ok, "peak_vram_mib": 21000.0}
        assert apply_final_health_checks(ok_gate_res, list(f_ok), {"optane_max_media_c": 60.0, "optane_all_ok": True, "ddr4_dimm_max_c": 60.0}) is True

        # Custom vram_cap_mib honored in _finalize/apply_final_health_checks
        custom_cap_res: dict[str, Any] = {"name": "custom-cap", "peak_vram_mib": 19500.0}
        assert apply_final_health_checks(custom_cap_res, [], {"optane_max_media_c": 60.0, "optane_all_ok": True, "ddr4_dimm_max_c": 60.0}, vram_cap_mib=19000.0) is False
        assert "VRAM_CAP_EXCEEDED" in custom_cap_res["flags"], custom_cap_res

        # Prompt salting prevents radix prefix cache collisions for reps > 6 and c8
        c1_salted = [salted_prompt("hy4-c1", i) for i in range(12)]
        assert len(set(c1_salted)) == 12, c1_salted
        c8_salted = [salted_prompt("hy4-c8", i) for i in range(8)]
        assert len(set(c8_salted)) == 8, c8_salted
        assert DEFAULT_LEDGER.startswith("/tmp/"), DEFAULT_LEDGER

        g_dr, f_dr = run_gates(_MockGateClient(greedy_drift=True), needle_contexts=[], run_anthropic=True, skip_greedy=False)
        assert g_dr["greedy_repeat"]["exact"] is False and "GATE_GREEDY_DRIFT" in f_dr, (g_dr, f_dr)
        dr_gate_res: dict[str, Any] = {"name": "gate-drift", "gates": g_dr, "peak_vram_mib": 21000.0}
        assert apply_final_health_checks(dr_gate_res, list(f_dr), {"optane_max_media_c": 60.0, "optane_all_ok": True, "ddr4_dimm_max_c": 60.0}) is False
        assert "GATE_GREEDY_DRIFT" in dr_gate_res["flags"] and dr_gate_res["ok"] is False, dr_gate_res

        g_unsep, f_unsep = run_gates(_MockGateClient(unseparated_reasoning=True), needle_contexts=[], run_anthropic=True, skip_greedy=False)
        assert g_unsep["reasoning"]["ok"] is False and "GATE_REASONING_FAIL" in f_unsep, (g_unsep, f_unsep)
        unsep_res: dict[str, Any] = {"name": "gate-unsep", "gates": g_unsep, "peak_vram_mib": 21000.0}
        assert apply_final_health_checks(unsep_res, list(f_unsep), {"optane_max_media_c": 60.0, "optane_all_ok": True, "ddr4_dimm_max_c": 60.0}) is False
    print("bench_hy4 self-test PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="tiberius-infer Hy4 benchmark & qualification harness")
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p_run = sub.add_parser("run")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--ledger", default=DEFAULT_LEDGER)
    p_run.add_argument("--frontier", default=None, help="Optional FRONTIER.jsonl path to export run")
    p_run.add_argument("--track", default=None, help="Frontier track name when --frontier is set")
    p_run.add_argument("--commit", default="local", help="Git commit SHA when --frontier is set")
    p_run.add_argument("--frontier-status", choices=("baseline", "accepted", "rejected"), default="accepted")
    p_run.add_argument("--notes", default="")

    p_ab = sub.add_parser("ab")
    p_ab.add_argument("--ledger", default=DEFAULT_LEDGER)
    p_ab.add_argument("--ctl-a", required=True)
    p_ab.add_argument("--cand", required=True)
    p_ab.add_argument("--ctl-b", required=True)
    p_ab.add_argument("--metric", default="c1_decode")
    p_ab.add_argument("--track", default=None, help="Optional frontier track for --metric score")

    p_show = sub.add_parser("show")
    p_show.add_argument("ledger", nargs="?", default=DEFAULT_LEDGER)

    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    if args.cmd == "show":
        return show_ledger(Path(args.ledger))
    if args.cmd == "ab":
        v = evaluate_ab(Path(args.ledger), args.ctl_a, args.cand, args.ctl_b, args.metric, track=args.track)
        print(json.dumps(v, indent=2))
        return 0 if v["accepted"] else 1
    if args.cmd == "run":
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        res = run_benchmark(cfg, Path(args.ledger))
        if args.frontier:
            if not args.track:
                print("ERROR: --track is required with --frontier", file=sys.stderr)
                return 2
            st = args.frontier_status if res.get("ok") else "rejected"
            export_to_frontier(
                res,
                frontier_path=Path(args.frontier),
                track=args.track,
                commit=args.commit,
                status=st,
                notes=args.notes,
                render_md=True,
            )
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
