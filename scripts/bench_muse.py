#!/usr/bin/env python3
"""Live benchmark, 8-gate HTTP qualification, A/B, and oracle harness for Muse-Glimmer-1.5-30B + DFlash-2.

Built on scripts/bench_common.py (Python 3.12+ stdlib only):
  - Pure-VRAM Muse-Glimmer-1.5-30B-UD-Q4_K_XL (draft=off and official DFlash-2 Q4_0 speculative)
  - GPU idle preflight + 2s VRAM/SysRAM watchdog (<= 21,504 MiB VRAM, <= 145.0 GiB SysRAM)
  - Optane media (<78C, 5/5 ok), DDR4 DIMM (<80C), and NUMA Zone-B spill (0.0 GiB) enforcement
  - c=1 median, optional sustained_30s, concurrent c=4, cold 4K/32K prefill
  - 8-gate HTTP qualification (load, chat, to=self reasoning separation, <atem:> tool round-trip,
    Anthropic SSE, 4K/32K needles, radix prefix cache, greedy repeatability)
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

DEFAULT_LEDGER = "/tmp/tiberius_muse_ledger.jsonl"
DEFAULT_CONFIG_FILES = (
    "configs/muse-glimmer-30b-q4k.json",
    "configs/muse-glimmer-30b-q4k-dflash2.json",
)


def infer_default_track(cfg: dict[str, Any]) -> str:
    explicit = str(cfg.get("track") or "").strip()
    if explicit:
        return explicit
    name_s = str(cfg.get("name") or "").lower()
    cmd_s = " ".join(str(x) for x in (cfg.get("launch_cmd") or [])).lower()
    env = cfg.get("env") or {}
    df_env = str(env.get("TI_MUSE_DFLASH2") or "").strip().lower() in ("1", "true", "on", "yes")
    is_df = ("dflash" in name_s) or df_env or ("--dflash2-gguf" in cmd_s)
    return "muse-glimmer-30b-q4k-dflash2" if is_df else "muse-glimmer-30b-q4k"


def extract_muse_component_metrics(
    before: dict[str, float],
    after: dict[str, float],
    metrics_out: dict[str, Any],
) -> None:
    def _delta(key: str) -> float:
        return max(0.0, float(after.get(key, 0.0)) - float(before.get(key, 0.0)))

    gpu_trunk_us = _delta('tiberius_infer_phase_us_total{engine="muse",phase="gpu_trunk"}')
    attn_us = _delta('tiberius_infer_component_us_total{engine="muse",component="attn"}')
    ffn_us = _delta('tiberius_infer_component_us_total{engine="muse",component="ffn"}')
    head_us = _delta('tiberius_infer_component_us_total{engine="muse",component="head"}')
    spec_draft_us = _delta('tiberius_infer_phase_us_total{engine="muse",phase="spec_draft"}')
    startup_ms = after.get('tiberius_infer_startup_ms{engine="muse"}')
    graphs = after.get('tiberius_infer_cuda_graphs{engine="muse"}')

    if gpu_trunk_us > 0:
        metrics_out["gpu_trunk_ms"] = round(gpu_trunk_us / 1000.0, 2)
    if attn_us > 0:
        metrics_out["attn_ms"] = round(attn_us / 1000.0, 2)
    if ffn_us > 0:
        metrics_out["ffn_ms"] = round(ffn_us / 1000.0, 2)
    if head_us > 0:
        metrics_out["head_ms"] = round(head_us / 1000.0, 2)
    if spec_draft_us > 0:
        metrics_out["dflash2_draft_ms"] = round(spec_draft_us / 1000.0, 2)
    if isinstance(startup_ms, (int, float)) and startup_ms > 0:
        metrics_out["engine_startup_ms"] = round(float(startup_ms), 1)
    if isinstance(graphs, (int, float)) and graphs > 0:
        metrics_out["cuda_graph_count"] = int(graphs)


def apply_muse_track_caps(
    rec: dict[str, Any],
    flags: list[str],
    track: str,
) -> None:
    import frontier  # noqa: E402

    spec = frontier.TRACKS.get(track) or {}
    zb_cap = spec.get("zone_b_spill_max_gib")
    zb_val = (rec.get("metrics") or {}).get("zone_b_spill_gib")
    if isinstance(zb_cap, (int, float)) and isinstance(zb_val, (int, float)):
        if float(zb_val) > float(zb_cap):
            flags.append(f"ZONE_B_SPILL_EXCEEDED:{zb_val}>{zb_cap}")


def run_gates(client: Any, cfg: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    return bench_common.run_gates(
        client,
        needle_contexts=[int(x) for x in cfg.get("needle_contexts", [4096, 32000])],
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
    model = cfg.get("model", "muse-glimmer-30b")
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
        deadline = t0 + float(cfg.get("startup_timeout_s", 600.0))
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
            extract_muse_component_metrics(m0, m1, metrics_out)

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
        apply_muse_track_caps(rec, flags, track)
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


def capture_oracle(base_url: str, out_path: Path, model: str = "muse-glimmer-30b") -> int:
    return bench_common.capture_oracle(base_url, out_path, model=model, prompts=ORACLE_PROMPTS)


def _self_test() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    import frontier  # noqa: E402

    for rel in DEFAULT_CONFIG_FILES:
        cfg_path = repo_root / rel
        assert cfg_path.is_file(), f"missing {cfg_path}"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert cfg["track"] in frontier.TRACKS, (rel, cfg.get("track"))
        assert infer_default_track(cfg) == cfg["track"], (rel, infer_default_track(cfg), cfg["track"])
        assert cfg["concurrencies"] == [4], (rel, cfg["concurrencies"])
        assert float(cfg["vram_cap_mib"]) <= 21504.0, (rel, cfg["vram_cap_mib"])
        assert float(cfg["ram_cap_gib"]) <= 145.0, (rel, cfg["ram_cap_gib"])
        cmd_s = " ".join(cfg.get("launch_cmd") or [])
        assert "${TI_MUSE_GGUF:-" in cmd_s, (rel, cmd_s)
        cmd, env = resolve_launch_config(
            cfg,
            environ={"TI_SERVER_BIN": "/opt/bin/ti-server", "TI_MUSE_GGUF": "/custom/muse.gguf", "PATH": ""},
            repo_root=repo_root,
        )
        assert cmd[0] == "/opt/bin/ti-server" and "/custom/muse.gguf" in cmd, (rel, cmd)
        assert env.get("TI_MUSE_CUDA_GRAPHS") == "1", (rel, env)

    assert infer_default_track({"name": "muse-run", "model": "muse-glimmer-30b"}) == "muse-glimmer-30b-q4k"
    assert infer_default_track({"name": "muse-dflash2-run", "model": "muse-glimmer-30b"}) == "muse-glimmer-30b-q4k-dflash2"

    bad_flags: list[str] = []
    apply_muse_track_caps({"metrics": {"zone_b_spill_gib": 0.25}}, bad_flags, "muse-glimmer-30b-q4k")
    assert any(f.startswith("ZONE_B_SPILL_EXCEEDED") for f in bad_flags), bad_flags

    comp_m: dict[str, Any] = {}
    extract_muse_component_metrics(
        {
            'tiberius_infer_phase_us_total{engine="muse",phase="gpu_trunk"}': 1000.0,
            'tiberius_infer_component_us_total{engine="muse",component="attn"}': 200.0,
            'tiberius_infer_component_us_total{engine="muse",component="ffn"}': 600.0,
            'tiberius_infer_component_us_total{engine="muse",component="head"}': 100.0,
        },
        {
            'tiberius_infer_phase_us_total{engine="muse",phase="gpu_trunk"}': 11000.0,
            'tiberius_infer_phase_us_total{engine="muse",phase="spec_draft"}': 1500.0,
            'tiberius_infer_component_us_total{engine="muse",component="attn"}': 2200.0,
            'tiberius_infer_component_us_total{engine="muse",component="ffn"}': 6600.0,
            'tiberius_infer_component_us_total{engine="muse",component="head"}': 1100.0,
            'tiberius_infer_startup_ms{engine="muse"}': 4200.0,
            'tiberius_infer_cuda_graphs{engine="muse"}': 12.0,
        },
        comp_m,
    )
    assert comp_m["gpu_trunk_ms"] == 10.0 and comp_m["attn_ms"] == 2.0 and comp_m["ffn_ms"] == 6.0, comp_m
    assert comp_m["head_ms"] == 1.0 and comp_m["dflash2_draft_ms"] == 1.5, comp_m
    assert comp_m["engine_startup_ms"] == 4200.0 and comp_m["cuda_graph_count"] == 12, comp_m

    with tempfile.TemporaryDirectory(prefix="bench_muse_test_") as td:
        tmp = Path(td)
        lp = tmp / "muse_ledger.jsonl"
        lp.write_text(
            "\n".join(
                [
                    json.dumps({"name": "m-a", "model": "muse-glimmer-30b", "track": "muse-glimmer-30b-q4k", "ok": True, "c1_decode": 42.0, "c4_aggregate": 120.0, "prefill_4096": 1500.0, "prefill_32000": 1400.0}),
                    json.dumps({"name": "m-c", "model": "muse-glimmer-30b", "track": "muse-glimmer-30b-q4k", "ok": True, "c1_decode": 50.0, "c4_aggregate": 135.0, "prefill_4096": 1600.0, "prefill_32000": 1500.0}),
                    json.dumps({"name": "m-b", "model": "muse-glimmer-30b", "track": "muse-glimmer-30b-q4k", "ok": True, "c1_decode": 42.5, "c4_aggregate": 121.0, "prefill_4096": 1510.0, "prefill_32000": 1410.0}),
                    json.dumps({"name": "m-reg", "model": "muse-glimmer-30b", "track": "muse-glimmer-30b-q4k", "ok": True, "c1_decode": 50.0, "c4_aggregate": 90.0, "prefill_4096": 1600.0, "prefill_32000": 1500.0}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        v_ok = evaluate_ab(lp, "m-a", "m-c", "m-b", "score")
        assert v_ok["accepted"] is True and v_ok["candidate"] > v_ok["ctl_a"], v_ok
        v_reg = evaluate_ab(lp, "m-a", "m-reg", "m-b", "score")
        assert v_reg["accepted"] is False and v_reg["regressions"], v_reg
        assert show_ledger(lp) == 0

        fp = tmp / "FRONTIER.jsonl"
        e_m = export_to_frontier(
            {
                "name": "muse-selftest",
                "model": "muse-glimmer-30b",
                "ok": True,
                "c1_decode": 85.0,
                "c4_aggregate": 140.0,
                "prefill_4096": 1800.0,
                "prefill_32000": 1650.0,
                "peak_vram_mib": 16800.0,
                "peak_sys_ram_gib": 6.0,
                "hw_end": {"optane_max_media_c": 60.0, "optane_all_ok": True, "ddr4_dimm_max_c": 58.0},
                "metrics": {"zone_b_spill_gib": 0.0},
                "fidelity": {"kld_mean": 0.008, "ppl_delta_pct": 0.3, "logit_cos": 0.997, "top1_agree_pct": 95.0},
            },
            frontier_path=fp,
            track="muse-glimmer-30b-q4k-dflash2",
            commit="dead123",
            status="accepted",
            render_md=True,
        )
        assert e_m["score"] > 90.0, e_m
        assert DEFAULT_LEDGER.startswith("/tmp/"), DEFAULT_LEDGER

    print("bench_muse self-test PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="tiberius-infer Muse-Glimmer-1.5-30B + DFlash-2 benchmark harness")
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
    p_or.add_argument("--model", default="muse-glimmer-30b")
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
