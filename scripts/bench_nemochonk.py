#!/usr/bin/env python3
"""Live benchmark, 6-gate HTTP qualification, A/B, and oracle harness for NemoChonk (Mistral 5).

Built on scripts/bench_common.py (Python 3.12+ stdlib only):
  - Supports NemoChonk-Nano-95B-A7B-Preview (VRAM + Zone-A _R4, 0% Optane spill) and
    NemoChonk-Flash-422B-A24B-Preview (3-tier VRAM + Zone-A _R4 + Optane DAX <= 11 GB/s)
  - GPU idle preflight + 2s VRAM/SysRAM watchdog (<= 21,504 MiB VRAM, <= 145.0 GiB SysRAM)
  - Optane media (<78C, 5/5 ok), DDR4 DIMM (<80C), NUMA Zone-B spill (0.0 GiB), and track BW caps
  - c=1 median, optional sustained_30s, concurrent c=4, cold 4K/32K prefill
  - 6-gate HTTP qualification (load, chat, [THINK] reasoning separation, [TOOL_CALLS] round-trip,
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

DEFAULT_LEDGER = "/tmp/tiberius_nemochonk_ledger.jsonl"
DEFAULT_CONFIG_FILES = (
    "configs/nemochonk-nano-mxfp4.json",
    "configs/nemochonk-nano-mxfp4-mtp.json",
)


def infer_default_track(cfg: dict[str, Any]) -> str:
    explicit = str(cfg.get("track") or "").strip()
    if explicit:
        return explicit
    model_s = str(cfg.get("model") or "").lower()
    name_s = str(cfg.get("name") or "").lower()
    cmd_s = " ".join(str(x) for x in (cfg.get("launch_cmd") or [])).lower()
    env = cfg.get("env") or {}
    is_flash = any(tok in (model_s + " " + name_s + " " + cmd_s) for tok in ("flash", "422b"))
    mtp_env = str(env.get("TI_NEMOCHONK_MTP") or "").strip().lower() in ("1", "true", "on", "yes")
    is_mtp = ("mtp" in name_s) or mtp_env or ("--mtp-draft-len 3" in cmd_s) or ("--mtp-draft-len 2" in cmd_s) or ("--mtp-draft-len 1" in cmd_s)
    if is_flash:
        return "nemochonk-flash-mxfp4-mtp" if is_mtp else "nemochonk-flash-mxfp4"
    return "nemochonk-nano-mxfp4-mtp" if is_mtp else "nemochonk-nano-mxfp4"


def extract_nemochonk_component_metrics(
    before: dict[str, float],
    after: dict[str, float],
    metrics_out: dict[str, Any],
) -> None:
    def _delta(key: str) -> float:
        return max(0.0, float(after.get(key, 0.0)) - float(before.get(key, 0.0)))

    gpu_trunk_us = _delta('tiberius_infer_phase_us_total{engine="nemochonk",phase="gpu_trunk"}')
    cpu_moe_us = _delta('tiberius_infer_phase_us_total{engine="nemochonk",phase="cpu_moe"}')
    vcache_promote_us = _delta('tiberius_infer_phase_us_total{engine="nemochonk",phase="pcie_dma"}')
    spec_draft_us = _delta('tiberius_infer_phase_us_total{engine="nemochonk",phase="spec_draft"}')
    gdp_us = _delta('tiberius_infer_component_us_total{engine="nemochonk",component="gdp"}')
    attn_dsa_us = _delta('tiberius_infer_component_us_total{engine="nemochonk",component="attn_dsa"}')
    gpu_moe_us = _delta('tiberius_infer_component_us_total{engine="nemochonk",component="gpu_moe"}')
    overlap_saved_us = _delta('tiberius_infer_component_us_total{engine="nemochonk",component="overlap_saved"}')
    wdown_skip = _delta('tiberius_infer_wdown_cols_total{engine="nemochonk",kind="skipped"}')
    wdown_tot = _delta('tiberius_infer_wdown_cols_total{engine="nemochonk",kind="total"}')
    promotes = _delta('tiberius_infer_vcache_promotes_total{engine="nemochonk"}')
    startup_ms = after.get('tiberius_infer_startup_ms{engine="nemochonk"}')

    if gpu_trunk_us > 0:
        metrics_out["gpu_trunk_ms"] = round(gpu_trunk_us / 1000.0, 2)
    if gdp_us > 0:
        metrics_out["gdp_ms"] = round(gdp_us / 1000.0, 2)
    if attn_dsa_us > 0:
        metrics_out["attn_dsa_ms"] = round(attn_dsa_us / 1000.0, 2)
    if gpu_moe_us > 0:
        metrics_out["gpu_moe_ms"] = round(gpu_moe_us / 1000.0, 2)
    if cpu_moe_us > 0:
        metrics_out["cpu_moe_ms"] = round(cpu_moe_us / 1000.0, 2)
    if overlap_saved_us > 0:
        metrics_out["overlap_saved_ms"] = round(overlap_saved_us / 1000.0, 2)
    if spec_draft_us > 0:
        metrics_out["mtp_draft_ms"] = round(spec_draft_us / 1000.0, 2)
    if "vram_hit_pct" in metrics_out:
        metrics_out["vcache_hit_pct"] = metrics_out["vram_hit_pct"]
    if wdown_tot > 0:
        metrics_out["wdown_zero_skip_pct"] = round(100.0 * wdown_skip / wdown_tot, 2)
    if promotes > 0:
        metrics_out["vcache_promotes"] = int(promotes)
    if vcache_promote_us > 0:
        metrics_out["vcache_promote_ms"] = round(vcache_promote_us / 1000.0, 2)
    if isinstance(startup_ms, (int, float)) and startup_ms > 0:
        metrics_out["engine_startup_ms"] = round(float(startup_ms), 1)


def apply_nemochonk_track_caps(
    rec: dict[str, Any],
    flags: list[str],
    track: str,
) -> None:
    import frontier  # noqa: E402

    spec = frontier.TRACKS.get(track) or {}
    opt_cap = spec.get("optane_read_max_gb_s")
    opt_read = (rec.get("metrics") or {}).get("optane_read_gb_s")
    if isinstance(opt_cap, (int, float)) and isinstance(opt_read, (int, float)):
        if float(opt_read) > float(opt_cap):
            flags.append(f"OPTANE_BW_CAP_EXCEEDED:{opt_read}>{opt_cap}")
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
    model = cfg.get("model", "nemochonk-nano-95b")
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
            extract_nemochonk_component_metrics(m0, m1, metrics_out)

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
        apply_nemochonk_track_caps(rec, flags, track)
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


def capture_oracle(base_url: str, out_path: Path, model: str = "nemochonk-nano-95b") -> int:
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
        assert "${TI_NEMOCHONK_GGUF:-" in cmd_s, (rel, cmd_s)
        cmd, env = resolve_launch_config(
            cfg,
            environ={"TI_SERVER_BIN": "/opt/bin/ti-server", "TI_NEMOCHONK_GGUF": "/custom/nc.gguf", "PATH": ""},
            repo_root=repo_root,
        )
        assert cmd[0] == "/opt/bin/ti-server" and "/custom/nc.gguf" in cmd, (rel, cmd)
        assert env.get("TI_NEMOCHONK_CPU_R4") == "1", (rel, env)

    assert infer_default_track({"name": "nemochonk-flash-run", "model": "nemochonk-flash-422b"}) == "nemochonk-flash-mxfp4"
    assert infer_default_track({"name": "nemochonk-flash-mtp", "model": "nemochonk-flash-422b"}) == "nemochonk-flash-mxfp4-mtp"

    # Track cap enforcement checks (Zone-B spill and Flash Optane BW cap)
    bad_flags: list[str] = []
    apply_nemochonk_track_caps({"metrics": {"zone_b_spill_gib": 0.25}}, bad_flags, "nemochonk-nano-mxfp4")
    assert any(f.startswith("ZONE_B_SPILL_EXCEEDED") for f in bad_flags), bad_flags
    bad_opt: list[str] = []
    apply_nemochonk_track_caps({"metrics": {"optane_read_gb_s": 12.5}}, bad_opt, "nemochonk-flash-mxfp4")
    assert any(f.startswith("OPTANE_BW_CAP_EXCEEDED") for f in bad_opt), bad_opt

    # Zero-alloc E2E component telemetry extraction check
    comp_m: dict[str, Any] = {"vram_hit_pct": 72.5, "r4_hit_pct": 100.0}
    extract_nemochonk_component_metrics(
        {
            'tiberius_infer_phase_us_total{engine="nemochonk",phase="gpu_trunk"}': 1000.0,
            'tiberius_infer_phase_us_total{engine="nemochonk",phase="cpu_moe"}': 500.0,
            'tiberius_infer_phase_us_total{engine="nemochonk",phase="pcie_dma"}': 250.0,
            'tiberius_infer_component_us_total{engine="nemochonk",component="gdp"}': 200.0,
            'tiberius_infer_component_us_total{engine="nemochonk",component="attn_dsa"}': 100.0,
            'tiberius_infer_component_us_total{engine="nemochonk",component="gpu_moe"}': 300.0,
            'tiberius_infer_component_us_total{engine="nemochonk",component="overlap_saved"}': 150.0,
            'tiberius_infer_wdown_cols_total{engine="nemochonk",kind="skipped"}': 880.0,
            'tiberius_infer_wdown_cols_total{engine="nemochonk",kind="total"}': 1000.0,
            'tiberius_infer_vcache_promotes_total{engine="nemochonk"}': 4.0,
        },
        {
            'tiberius_infer_phase_us_total{engine="nemochonk",phase="gpu_trunk"}': 11000.0,
            'tiberius_infer_phase_us_total{engine="nemochonk",phase="cpu_moe"}': 6500.0,
            'tiberius_infer_phase_us_total{engine="nemochonk",phase="pcie_dma"}': 1750.0,
            'tiberius_infer_phase_us_total{engine="nemochonk",phase="spec_draft"}': 2500.0,
            'tiberius_infer_component_us_total{engine="nemochonk",component="gdp"}': 4200.0,
            'tiberius_infer_component_us_total{engine="nemochonk",component="attn_dsa"}': 1600.0,
            'tiberius_infer_component_us_total{engine="nemochonk",component="gpu_moe"}': 3300.0,
            'tiberius_infer_component_us_total{engine="nemochonk",component="overlap_saved"}': 5150.0,
            'tiberius_infer_wdown_cols_total{engine="nemochonk",kind="skipped"}': 9680.0,
            'tiberius_infer_wdown_cols_total{engine="nemochonk",kind="total"}': 11000.0,
            'tiberius_infer_vcache_promotes_total{engine="nemochonk"}': 28.0,
            'tiberius_infer_startup_ms{engine="nemochonk"}': 11200.0,
        },
        comp_m,
    )
    assert comp_m["gpu_trunk_ms"] == 10.0 and comp_m["gdp_ms"] == 4.0 and comp_m["attn_dsa_ms"] == 1.5, comp_m
    assert comp_m["gpu_moe_ms"] == 3.0 and comp_m["cpu_moe_ms"] == 6.0 and comp_m["overlap_saved_ms"] == 5.0, comp_m
    assert comp_m["mtp_draft_ms"] == 2.5 and comp_m["wdown_zero_skip_pct"] == 88.0 and comp_m["vcache_promotes"] == 24, comp_m
    assert comp_m["vcache_promote_ms"] == 1.5, comp_m
    assert comp_m["vcache_hit_pct"] == 72.5 and comp_m["engine_startup_ms"] == 11200.0, comp_m

    with tempfile.TemporaryDirectory(prefix="bench_nemochonk_test_") as td:
        tmp = Path(td)
        lp = tmp / "nemochonk_ledger.jsonl"
        lp.write_text(
            "\n".join(
                [
                    json.dumps({"name": "nc-a", "model": "nemochonk-nano-95b", "track": "nemochonk-nano-mxfp4", "ok": True, "c1_decode": 42.0, "c4_aggregate": 78.0, "prefill_4096": 1500.0, "prefill_32000": 1200.0}),
                    json.dumps({"name": "nc-c", "model": "nemochonk-nano-95b", "track": "nemochonk-nano-mxfp4", "ok": True, "c1_decode": 50.0, "c4_aggregate": 90.0, "prefill_4096": 1550.0, "prefill_32000": 1240.0}),
                    json.dumps({"name": "nc-b", "model": "nemochonk-nano-95b", "track": "nemochonk-nano-mxfp4", "ok": True, "c1_decode": 42.5, "c4_aggregate": 79.0, "prefill_4096": 1510.0, "prefill_32000": 1210.0}),
                    json.dumps({"name": "nc-reg", "model": "nemochonk-nano-95b", "track": "nemochonk-nano-mxfp4", "ok": True, "c1_decode": 50.0, "c4_aggregate": 62.0, "prefill_4096": 1550.0, "prefill_32000": 1240.0}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        v_ok = evaluate_ab(lp, "nc-a", "nc-c", "nc-b", "score")
        assert v_ok["accepted"] is True and v_ok["candidate"] > v_ok["ctl_a"], v_ok
        v_reg = evaluate_ab(lp, "nc-a", "nc-reg", "nc-b", "score")
        assert v_reg["accepted"] is False and v_reg["regressions"], v_reg
        assert show_ledger(lp) == 0

        class _MockNemoChonkClient:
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
                return {"data": [{"id": "nemochonk-nano-95b"}]}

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
                    "ttft": 0.04,
                    "t0": 0.0,
                    "t_end": 0.35,
                    "wall": 0.35,
                    "decode_tps": 48.0,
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
        g_ok, f_ok = run_gates(_MockNemoChonkClient(), gate_cfg)
        assert f_ok == [] and g_ok["chat"]["ok"] and g_ok["reasoning"]["ok"] and g_ok["tools"]["ok"] and g_ok["radix_cache"]["ok"], (g_ok, f_ok)
        _, f_bad_chat = run_gates(_MockNemoChonkClient(chat_reply="nope"), gate_cfg)
        assert "GATE_CHAT_FAIL" in f_bad_chat, f_bad_chat
        _, f_bad_sep = run_gates(_MockNemoChonkClient(reasoning_text="", reasoning_ans="1161"), gate_cfg)
        assert "GATE_REASONING_FAIL" in f_bad_sep, f_bad_sep
        _, f_bad_anth = run_gates(_MockNemoChonkClient(anth_events=["message_start"]), gate_cfg)
        assert "GATE_ANTHROPIC_FAIL" in f_bad_anth, f_bad_anth
        _, f_bad_greedy = run_gates(_MockNemoChonkClient(greedy_drift=True), gate_cfg)
        assert "GATE_GREEDY_DRIFT" in f_bad_greedy, f_bad_greedy

        fp = tmp / "FRONTIER.jsonl"
        e_nc = export_to_frontier(
            {
                "name": "nemochonk-nano-selftest",
                "model": "nemochonk-nano-95b",
                "ok": True,
                "c1_decode": 46.0,
                "c4_aggregate": 82.0,
                "prefill_4096": 1500.0,
                "prefill_32000": 1200.0,
                "peak_vram_mib": 20400.0,
                "peak_sys_ram_gib": 58.0,
                "hw_end": {"optane_max_media_c": 65.0, "optane_all_ok": True, "ddr4_dimm_max_c": 62.0},
                "metrics": {"zone_b_spill_gib": 0.0, "vram_hit_pct": 54.0},
                "fidelity": {"kld_mean": 0.012, "ppl_delta_pct": 0.4, "logit_cos": 0.996, "top1_agree_pct": 94.0},
            },
            frontier_path=fp,
            track="nemochonk-nano-mxfp4-mtp",
            commit="dead123",
            status="accepted",
            render_md=True,
        )
        assert e_nc["score"] > 50.0, e_nc
        assert DEFAULT_LEDGER.startswith("/tmp/"), DEFAULT_LEDGER

    print("bench_nemochonk self-test PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="tiberius-infer NemoChonk (Mistral 5) benchmark harness")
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
    p_or.add_argument("--model", default="nemochonk-nano-95b")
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
