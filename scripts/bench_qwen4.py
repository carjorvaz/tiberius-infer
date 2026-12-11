#!/usr/bin/env python3
"""Live benchmark, 6-gate, A/B, and oracle harness for Qwen3.8-Flash-Next (QFN) and Qwen4-35B-A3B.

Built on scripts/bench_common.py (Python 3.12+ stdlib only):
  - Supports both 8-slot pure-VRAM qwen4-35b-* and 4-slot Zone-A+Optane-PLE qfn-* configs
  - GPU idle preflight + 2s VRAM/SysRAM watchdog + Optane/DDR4 thermal health checks
  - c=1 median, optional sustained_30s, concurrent c=4/c=8, cold 4K/32K prefill
  - 6-gate qualification (load, chat, reasoning, tools, Anthropic SSE, needles, radix, greedy)
  - Interleaved Control -> Candidate -> Control A/B, ledger viewer, oracle capture & frontier export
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
    ORACLE_PROMPTS,
    PROMPTS,
    RAM_CAP_GIB,
    VRAM_CAP_MIB,
    MemWatch,
    OpenAIClient,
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
    looping,
    metrics_delta,
    resolve_launch_config,
    scrape_metrics,
    show_ledger,
)

DEFAULT_LEDGER = "/tmp/tiberius_qwen4_ledger.jsonl"


def infer_default_track(cfg: dict[str, Any]) -> str:
    explicit = str(cfg.get("track") or "").strip()
    if explicit:
        return explicit
    model_s = str(cfg.get("model") or "").lower()
    name_s = str(cfg.get("name") or "").lower()
    if "qfn" in model_s or "qwen3.8" in model_s or "qfn" in name_s or "qwen3.8" in name_s:
        if "dflash2" in name_s:
            return "qfn-iq3s-dflash2"
        if "q6k" in name_s:
            return "qfn-q6k"
        if "iq4xs" in name_s:
            return "qfn-iq4xs"
        return "qfn-iq3s"
    if "mtp" in name_s:
        return "qwen4-35b-iq3s-mtp"
    if "iq3xxs" in name_s:
        return "qwen4-35b-iq3xxs"
    return "qwen4-35b-iq3s"


def run_gates(client: Any, cfg: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    return bench_common.run_gates(
        client,
        needle_contexts=[int(x) for x in cfg.get("needle_contexts", [])],
        run_anthropic=bool(cfg.get("run_anthropic", True)),
        skip_greedy=bool(cfg.get("skip_greedy", False)),
        run_radix=bool(cfg.get("run_radix", True)),
        profile="qwen4",
    )


def run_benchmark(cfg: dict[str, Any], ledger_path: Path | None) -> tuple[int, dict[str, Any]]:
    if not cfg.get("attach") and not cfg.get("skip_idle_check"):
        idle, msg = check_gpu_idle()
        if not idle:
            raise SystemExit(f"Preflight GPU idle check failed: {msg}")

    launch_cmd, env = resolve_launch_config(cfg)
    log_path = Path(expand_template(str(cfg.get("log_path", f"/tmp/ti_{cfg['name']}.log")), env))
    logf = log_path.open("w", encoding="utf-8")
    base_url = cfg.get("base_url", "http://127.0.0.1:8080")
    model = cfg.get("model", "qwen3.8-flash-next")
    track = infer_default_track(cfg)

    proc: subprocess.Popen[Any] | None = None
    if launch_cmd and not cfg.get("attach"):
        proc = subprocess.Popen(launch_cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    def stop_proc() -> None:
        graceful_stop_process(proc)

    client = OpenAIClient(base_url, model, timeout=float(cfg.get("request_timeout_s", 1800.0)))
    flags: list[str] = []
    vram_cap_mib = float(cfg.get("vram_cap_mib", VRAM_CAP_MIB))
    ram_cap_gib = float(cfg.get("ram_cap_gib", RAM_CAP_GIB))
    allow_missing_thermals = bool(cfg.get("offline") or cfg.get("dry_run") or cfg.get("allow_missing_thermals", False))
    watch = MemWatch(
        proc.pid if proc else None,
        stop_proc if proc else (lambda: None),
        vram_cap_mib=vram_cap_mib,
        ram_cap_gib=ram_cap_gib,
    )
    watch.start()

    startup_s: float | None = None
    hw_start: dict[str, Any] | None = None
    ttfts: list[float] = []
    c1_rates: list[float] = []
    c1_med: float | None = None
    sustained_tps: float | None = None
    sustained_tok: int | None = None
    conc_res: dict[str, Any] = {}
    prefill_res: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    metrics_out: dict[str, Any] = {}
    m0: dict[str, float] = {}
    m1: dict[str, float] = {}
    t_m0: float | None = None
    t_m1: float | None = None

    try:
        t0 = time.monotonic()
        deadline = t0 + float(cfg.get("startup_timeout_s", 900.0))
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"server exited early with {proc.returncode}; see {log_path}")
            if watch.tripped_reason:
                raise RuntimeError(f"watchdog tripped during startup: {watch.tripped_reason}")
            if client.health():
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("server startup timeout")
        startup_s = round(time.monotonic() - t0, 2)
        hw_start = hardware_snapshot(proc.pid if proc else None)
        print(
            f"healthy in {startup_s}s pid={proc.pid if proc else 'attach'} rss={hw_start.get('proc_vmrss_gib')}GiB",
            flush=True,
        )

        # Warmup
        client.chat_stream(
            [{"role": "user", "content": "Say hi in one word."}],
            max_tokens=16,
            temperature=0.0,
            enable_thinking=False,
        )
        m0 = scrape_metrics(base_url)
        t_m0 = time.monotonic()

        reps = int(cfg.get("reps", 6))
        max_dec = int(cfg.get("max_decode_tokens", 128))
        temp = float(cfg.get("temperature", 0.6))
        for i in range(reps):
            r = client.chat_stream(
                [{"role": "user", "content": f"[{i}] " + PROMPTS[i % len(PROMPTS)]}],
                max_tokens=max_dec,
                temperature=temp,
                enable_thinking=False,
            )
            if r["decode_tps"]:
                c1_rates.append(round(r["decode_tps"], 2))
            if looping(r["text"]):
                flags.append("LOOP")
            ttfts.append(r["ttft"] * 1000.0)
        c1_med = round(statistics.median(c1_rates), 2) if c1_rates else None
        print(f"c1 median {c1_med} {c1_rates}", flush=True)

        if cfg.get("sustained_30s", False):
            rs = client.chat_stream(
                [
                    {
                        "role": "user",
                        "content": "Write a comprehensive technical deep-dive into B-tree storage engines and WAL recovery.",
                    }
                ],
                max_tokens=1024,
                temperature=temp,
                enable_thinking=False,
                ignore_eos=True,
            )
            sustained_tps = round(rs["decode_tps"], 2) if rs["decode_tps"] else None
            sustained_tok = rs["completion_tokens"]
            print(f"sustained_30s {sustained_tps} tok={sustained_tok}", flush=True)

        for n in cfg.get("concurrencies", [4]):
            n = int(n)
            if n <= 1:
                continue
            with ThreadPoolExecutor(max_workers=n) as ex:
                rs = list(
                    ex.map(
                        lambda idx: client.chat_stream(
                            [{"role": "user", "content": f"[c{n}-{idx}] " + PROMPTS[idx % len(PROMPTS)]}],
                            max_tokens=max_dec,
                            temperature=temp,
                            enable_thinking=False,
                        ),
                        range(n),
                    )
                )
            tot_tok = sum((x["completion_tokens"] or 0) for x in rs)
            wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
            conc_res[f"c{n}_aggregate"] = round(tot_tok / wall, 2) if wall > 0 else None
            conc_res[f"c{n}_per_stream"] = [round(x["decode_tps"] or 0.0, 2) for x in rs]
            print(f"c{n} aggregate {conc_res[f'c{n}_aggregate']} {conc_res[f'c{n}_per_stream']}", flush=True)

        for tgt in cfg.get("prefill_lengths", [4096, 32000]):
            doc, _ = build_needle_document(int(tgt), seed=9000 + int(tgt), needles=1)
            rp = client.chat_stream(
                [{"role": "user", "content": doc + "\nReply with OK."}],
                max_tokens=8,
                temperature=0.0,
                enable_thinking=False,
            )
            pt = rp["prompt_tokens"] or int(tgt)
            ptps = round(pt / rp["ttft"], 1) if rp["ttft"] > 0 else None
            prefill_res[f"prefill_{tgt}"] = ptps
            prefill_res[f"prefill_{tgt}_tokens"] = pt
            prefill_res[f"prefill_{tgt}_ttft_ms"] = round(rp["ttft"] * 1000.0, 1)
            print(f"prefill ~{tgt}: {ptps} tok/s ({pt} tok, ttft={round(rp['ttft']*1000,1)} ms)", flush=True)

        if cfg.get("run_gates", True):
            gates, gate_flags = run_gates(client, cfg)
            flags.extend(gate_flags)

        m1 = scrape_metrics(base_url)
        t_m1 = time.monotonic()
    except Exception as exc:
        flags.append(f"ERROR:{exc!r}")
    finally:
        hw_end = hardware_snapshot(proc.pid if proc else None)
        watch.stop_ev.set()
        if watch.tripped_reason:
            flags.append(f"MEM_CAP:{watch.tripped_reason}")

        elapsed_s = (t_m1 - t_m0) if (t_m0 is not None and t_m1 is not None and t_m1 > t_m0) else None
        if m0 or m1 or hw_end.get("numa"):
            metrics_out = metrics_delta(
                m0,
                m1,
                elapsed_s=elapsed_s,
                numa_start=(hw_start or {}).get("numa"),
                numa_end=hw_end.get("numa"),
            )

        rec: dict[str, Any] = {
            "name": cfg["name"],
            "track": track,
            "model": model,
            "base_url": base_url,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "startup_s": startup_s,
            "ttft_short_ms": round(statistics.median(ttfts), 1) if ttfts else None,
            "c1_decode": c1_med,
            "c1_all": c1_rates,
            "sustained_c1_decode": sustained_tps,
            "sustained_c1_tokens": sustained_tok,
            **conc_res,
            **prefill_res,
            "peak_vram_mib": round(watch.peak_vram_mib, 1),
            "peak_sys_ram_gib": round(watch.peak_used_ram_gib, 2),
            "peak_rss_gib": round(watch.peak_rss_gib, 2),
            "peak_anon_gib": round(watch.peak_anon_gib, 2),
            "engram_enabled": infer_engram_enabled(cfg, launch_cmd),
            "gates": gates,
            "metrics": metrics_out,
            "hw_start": hw_start,
            "hw_end": hw_end,
        }
        apply_final_health_checks(
            rec,
            flags,
            hw_end,
            vram_cap_mib=vram_cap_mib,
            ram_cap_gib=ram_cap_gib,
            allow_missing_thermals=allow_missing_thermals,
        )
        print(json.dumps(rec, indent=2), flush=True)
        if ledger_path:
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        stop_proc()
        logf.close()
    return (0 if rec["ok"] else 1), rec


def capture_oracle(base_url: str, out_path: Path, model: str = "qwen3.8-flash-next") -> int:
    return bench_common.capture_oracle(base_url, out_path, model=model, prompts=ORACLE_PROMPTS)


def _self_test() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    import frontier  # noqa: E402

    # Validate repository QFN and Qwen4-35B configs
    qfn_cfg_path = repo_root / "configs" / "qfn-iq3s-dflash2.json"
    q4_cfg_path = repo_root / "configs" / "qwen4-35b-iq3s.json"
    assert qfn_cfg_path.is_file(), f"missing {qfn_cfg_path}"
    assert q4_cfg_path.is_file(), f"missing {q4_cfg_path}"

    qfn_cfg = json.loads(qfn_cfg_path.read_text(encoding="utf-8"))
    assert qfn_cfg["concurrencies"] == [4], qfn_cfg["concurrencies"]
    assert qfn_cfg["sustained_30s"] is True and qfn_cfg["run_radix"] is True, qfn_cfg
    assert qfn_cfg["track"] == "qfn-iq3s-dflash2" and qfn_cfg["track"] in frontier.TRACKS
    assert infer_default_track(qfn_cfg) == "qfn-iq3s-dflash2"

    q4_cfg = json.loads(q4_cfg_path.read_text(encoding="utf-8"))
    assert q4_cfg["concurrencies"] == [4, 8], q4_cfg["concurrencies"]
    assert "--max-slots" in q4_cfg["launch_cmd"] and "8" in q4_cfg["launch_cmd"], q4_cfg["launch_cmd"]
    assert q4_cfg["track"] == "qwen4-35b-iq3s" and q4_cfg["track"] in frontier.TRACKS
    assert infer_default_track(q4_cfg) == "qwen4-35b-iq3s"

    qfn_cmd, qfn_env = resolve_launch_config(
        qfn_cfg,
        environ={"TI_SERVER_BIN": "/opt/bin/ti-server", "TI_QFN_GGUF": "/custom/qfn.gguf", "PATH": ""},
        repo_root=repo_root,
    )
    assert qfn_cmd[0] == "/opt/bin/ti-server" and "/custom/qfn.gguf" in qfn_cmd and qfn_env["TI_QWEN4_SPEC_MODE"] == "dflash2"

    q4_cmd, _ = resolve_launch_config(
        q4_cfg,
        environ={"TI_SERVER_BIN": "/opt/bin/ti-server", "TI_QWEN4_GGUF": "/custom/qwen4.gguf", "PATH": ""},
        repo_root=repo_root,
    )
    assert q4_cmd[0] == "/opt/bin/ti-server" and "/custom/qwen4.gguf" in q4_cmd

    # Long-context single-slot configs must not contradict --max-slots 1 and must use templated env paths
    for lc_name in ("qfn-iq3s-262k.json", "qfn-iq3s-512k-uva.json", "qfn-iq3s-1m-clockcache.json", "qwen4-35b-iq3s-1m.json"):
        lc_cfg = json.loads((repo_root / "configs" / lc_name).read_text(encoding="utf-8"))
        assert lc_cfg.get("track") in frontier.TRACKS, (lc_name, lc_cfg.get("track"))
        assert lc_cfg.get("concurrencies") == [1], (lc_name, lc_cfg.get("concurrencies"))
        cmd_s = " ".join(lc_cfg.get("launch_cmd") or [])
        assert "--max-slots 1" in cmd_s and "${" in cmd_s, (lc_name, cmd_s)

    with tempfile.TemporaryDirectory(prefix="bench_qwen4_test_") as td:
        tmp = Path(td)

        # 4-slot QFN A/B (dsv41 formula) + 8-slot Qwen4-35B A/B (hy4 formula)
        lp = tmp / "qwen4_ledger.jsonl"
        lp.write_text(
            "\n".join(
                [
                    json.dumps({"name": "qfn-a", "model": "qwen3.8-flash-next", "track": "qfn-iq3s-dflash2", "ok": True, "c1_decode": 38.0, "c4_aggregate": 55.0, "prefill_4096": 1100.0, "prefill_32000": 950.0}),
                    json.dumps({"name": "qfn-c", "model": "qwen3.8-flash-next", "track": "qfn-iq3s-dflash2", "ok": True, "c1_decode": 44.0, "c4_aggregate": 60.0, "prefill_4096": 1120.0, "prefill_32000": 960.0}),
                    json.dumps({"name": "qfn-b", "model": "qwen3.8-flash-next", "track": "qfn-iq3s-dflash2", "ok": True, "c1_decode": 38.5, "c4_aggregate": 55.2, "prefill_4096": 1105.0, "prefill_32000": 952.0}),
                    json.dumps({"name": "q4-a", "model": "qwen4-35b-a3b", "track": "qwen4-35b-iq3s", "ok": True, "c1_decode": 100.0, "c4_aggregate": 220.0, "c8_aggregate": 300.0, "prefill_4096": 2200.0, "prefill_32000": 1700.0}),
                    json.dumps({"name": "q4-c", "model": "qwen4-35b-a3b", "track": "qwen4-35b-iq3s", "ok": True, "c1_decode": 112.0, "c4_aggregate": 240.0, "c8_aggregate": 325.0, "prefill_4096": 2250.0, "prefill_32000": 1750.0}),
                    json.dumps({"name": "q4-b", "model": "qwen4-35b-a3b", "track": "qwen4-35b-iq3s", "ok": True, "c1_decode": 101.0, "c4_aggregate": 221.0, "c8_aggregate": 302.0, "prefill_4096": 2210.0, "prefill_32000": 1710.0}),
                    json.dumps({"name": "q4-reg", "model": "qwen4-35b-a3b", "track": "qwen4-35b-iq3s", "ok": True, "c1_decode": 112.0, "c4_aggregate": 190.0, "c8_aggregate": 325.0, "prefill_4096": 2250.0, "prefill_32000": 1750.0}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        v_qfn = evaluate_ab(lp, "qfn-a", "qfn-c", "qfn-b", "score")
        assert v_qfn["accepted"] is True and v_qfn["candidate"] > v_qfn["ctl_a"], v_qfn
        v_q4 = evaluate_ab(lp, "q4-a", "q4-c", "q4-b", "score")
        assert v_q4["accepted"] is True and v_q4["candidate"] > v_q4["ctl_a"], v_q4
        v_reg = evaluate_ab(lp, "q4-a", "q4-reg", "q4-b", "score")
        assert v_reg["accepted"] is False and v_reg["regressions"], v_reg
        assert show_ledger(lp) == 0

        class _MockQwen4Client:
            def __init__(
                self,
                chat_reply: str = "HELLO",
                reasoning_text: str = "27*43 = 1161",
                reasoning_ans: str = "1161",
                anth_events: list[str] | None = None,
                greedy_drift: bool = False,
            ) -> None:
                self.chat_reply = chat_reply
                self.reasoning_text = reasoning_text
                self.reasoning_ans = reasoning_ans
                self.anth_events = ["message_start", "message_stop"] if anth_events is None else anth_events
                self.greedy_drift = greedy_drift
                self.greedy_calls = 0

            def models(self) -> dict[str, Any]:
                return {"data": [{"id": "qwen3.8-flash-next"}]}

            def anthropic_stream(self, prompt: str, max_tokens: int = 32) -> dict[str, Any]:
                ok = ("message_start" in self.anth_events) and ("message_stop" in self.anth_events)
                return {"ok": ok, "events": self.anth_events, "text": "OK"}

            def chat_stream(
                self,
                messages: list[dict[str, Any]],
                max_tokens: int = 128,
                temperature: float = 0.6,
                tools: list[dict[str, Any]] | None = None,
                enable_thinking: bool = True,
                ignore_eos: bool = False,
                seed: int | None = None,
            ) -> dict[str, Any]:
                base = {
                    "content": "",
                    "reasoning": "",
                    "text": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "prompt_tokens": 32,
                    "completion_tokens": 16,
                    "cached_tokens": 0,
                    "ttft": 0.05,
                    "t0": 0.0,
                    "t_end": 0.4,
                    "wall": 0.4,
                    "decode_tps": 42.0,
                    "timings": None,
                }
                last = str(messages[-1].get("content") or "")
                if "HELLO" in last:
                    base.update(content=self.chat_reply, text=self.chat_reply)
                elif "27 * 43" in last:
                    base.update(
                        reasoning=self.reasoning_text,
                        content=self.reasoning_ans,
                        text=self.reasoning_text + self.reasoning_ans,
                    )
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
                elif "Summarize in 1 sentence." in last:
                    base.update(cached_tokens=160, content="Summary.", text="Summary.")
                elif last == PROMPTS[0]:
                    self.greedy_calls += 1
                    txt = "class LRUCache: pass" if (not self.greedy_drift or self.greedy_calls == 1) else "class LRUCache: drift"
                    base.update(content=txt, text=txt)
                else:
                    base.update(content="ok", text="ok")
                return base

        gate_cfg = {"run_anthropic": True, "run_radix": True, "needle_contexts": [], "skip_greedy": False}
        g_ok, f_ok = run_gates(_MockQwen4Client(), gate_cfg)
        assert f_ok == [] and g_ok["chat"]["ok"] and g_ok["reasoning"]["ok"] and g_ok["tools"]["ok"] and g_ok["radix_cache"]["ok"], (g_ok, f_ok)
        _, f_bad_chat = run_gates(_MockQwen4Client(chat_reply="nope"), gate_cfg)
        assert "GATE_CHAT_FAIL" in f_bad_chat, f_bad_chat
        _, f_bad_sep = run_gates(_MockQwen4Client(reasoning_text="", reasoning_ans="1161"), gate_cfg)
        assert "GATE_REASONING_FAIL" in f_bad_sep, f_bad_sep
        _, f_bad_anth = run_gates(_MockQwen4Client(anth_events=["message_start"]), gate_cfg)
        assert "GATE_ANTHROPIC_FAIL" in f_bad_anth, f_bad_anth
        _, f_bad_greedy = run_gates(_MockQwen4Client(greedy_drift=True), gate_cfg)
        assert "GATE_GREEDY_DRIFT" in f_bad_greedy, f_bad_greedy

        # Frontier export for both QFN (dsv41 formula) and Qwen4-35B (hy4 formula)
        fp = tmp / "FRONTIER.jsonl"
        e_qfn = export_to_frontier(
            {
                "name": "qfn-selftest",
                "model": "qwen3.8-flash-next",
                "ok": True,
                "c1_decode": 40.0,
                "c4_aggregate": 60.0,
                "prefill_4096": 1000.0,
                "prefill_32000": 800.0,
                "peak_vram_mib": 20800.0,
                "peak_sys_ram_gib": 70.0,
                "hw_end": {"optane_max_media_c": 66.0, "optane_all_ok": True, "ddr4_dimm_max_c": 65.0},
                "metrics": {"zone_b_spill_gib": 0.0, "vram_hit_pct": 62.5, "engram_enabled": True},
                "fidelity": {"kld_mean": 0.035, "ppl_delta_pct": 1.8, "logit_cos": 0.981, "top1_agree_pct": 85.0},
            },
            frontier_path=fp,
            track="qfn-iq3s-dflash2",
            commit="dead123",
            status="accepted",
            render_md=True,
        )
        assert abs(e_qfn["score"] - 47.0) < 1e-6, e_qfn

        e_q4 = export_to_frontier(
            {
                "name": "q4-selftest",
                "model": "qwen4-35b-a3b",
                "ok": True,
                "c1_decode": 100.0,
                "c4_aggregate": 200.0,
                "c8_aggregate": 300.0,
                "prefill_4096": 2000.0,
                "prefill_32000": 1600.0,
                "peak_vram_mib": 19100.0,
                "peak_sys_ram_gib": 14.0,
                "hw_end": {"optane_max_media_c": 60.0, "optane_all_ok": True, "ddr4_dimm_max_c": 58.0},
                "metrics": {"engram_enabled": True},
                "fidelity": {"kld_mean": 0.025, "ppl_delta_pct": 1.2, "logit_cos": 0.985, "top1_agree_pct": 88.0},
            },
            frontier_path=fp,
            track="qwen4-35b-iq3s",
            commit="dead123",
            status="accepted",
            render_md=True,
        )
        assert abs(e_q4["score"] - 153.5) < 1e-6, e_q4
        assert DEFAULT_LEDGER.startswith("/tmp/"), DEFAULT_LEDGER

    print("bench_qwen4 self-test PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="tiberius-infer Qwen3.8-Flash-Next (QFN) / Qwen4-35B-A3B benchmark harness")
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p_run = sub.add_parser("run")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--ledger", default=DEFAULT_LEDGER)
    p_run.add_argument("--frontier", default=None, help="Optional FRONTIER.jsonl path to export run")
    p_run.add_argument("--track", default=None, help="Frontier track name when --frontier is set (default: from config)")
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

    p_or = sub.add_parser("oracle")
    p_or.add_argument("--base-url", default="http://127.0.0.1:8080")
    p_or.add_argument("--model", default="qwen3.8-flash-next")
    p_or.add_argument("--out", required=True)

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
        rc, rec = run_benchmark(cfg, Path(args.ledger))
        if args.frontier:
            eff_track = args.track or infer_default_track(cfg)
            st = args.frontier_status if rec.get("ok") else "rejected"
            export_to_frontier(
                rec,
                frontier_path=Path(args.frontier),
                track=eff_track,
                commit=args.commit,
                status=st,
                notes=args.notes,
                render_md=True,
            )
        return rc
    if args.cmd == "oracle":
        return capture_oracle(args.base_url, Path(args.out), model=args.model)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
