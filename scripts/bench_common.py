#!/usr/bin/env python3
"""Shared stdlib-only HTTP benchmark, watchdog, A/B, and gate primitives for tiberius-infer.

Zero external dependencies (Python 3.12+ stdlib only):
  - Shared prompt panels, watchdog/thermal caps, and template/binary resolution
  - GPU idle preflight (util < 5%, VRAM < 50 MiB, 0 compute apps) + 2s MemWatch
  - Prometheus /metrics scraper, IPMI DIMM & Optane ndctl thermal telemetry
  - Unified OpenAIClient (/health, /v1/models, /tokenize, /completion, /v1/chat/completions, /v1/messages)
  - Parameterized 6-gate qualification runner (profile="hy4" | "dsv41" | "qwen4")
  - Interleaved Control -> Candidate -> Control A/B evaluation, ledger view & FRONTIER.jsonl export
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import shutil
import string
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROMPTS: list[str] = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]

FILLER_WORDS: list[str] = (
    "river stone paper cloud engine garden silver market winter orange signal "
    "harbor violet candle forest mirror thunder copper meadow lantern"
).split()

ORACLE_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "token_16_short",
        "kind": "completion",
        "prompt": "The capital of France is Paris, and the capital of Portugal is",
    },
    {
        "id": "reasoning_hw",
        "kind": "chat",
        "messages": [
            {
                "role": "user",
                "content": "Briefly explain why 5-channel DDR4 beats single-channel DDR4 for sparse MoE inference.",
            }
        ],
    },
    {
        "id": "code_rust",
        "kind": "chat",
        "messages": [
            {
                "role": "user",
                "content": "Write a concise Rust function using binary search to find a sorted slice element.",
            }
        ],
    },
]

VRAM_CAP_MIB = 21_504.0  # 21.0 GiB
RAM_CAP_GIB = 145.0
OPTANE_WARN_C = 78.0
DIMM_WARN_C = 80.0
IDLE_VRAM_MAX_MIB = 50.0
IDLE_UTIL_MAX_PCT = 5.0

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def expand_template(value: str, environ: dict[str, str]) -> str:
    def _repl(match: re.Match[str]) -> str:
        var = match.group(1)
        default = match.group(2)
        val = environ.get(var)
        if val is not None and val != "":
            return val
        return default if default is not None else ""

    return _ENV_VAR_RE.sub(_repl, value)


def resolve_launch_config(
    cfg: dict[str, Any],
    environ: dict[str, str] | None = None,
    repo_root: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    base_env = dict(os.environ if environ is None else environ)
    root = repo_root or Path(__file__).resolve().parent.parent

    merged_env = dict(base_env)
    for k, raw_v in (cfg.get("env") or {}).items():
        raw_s = str(raw_v)
        expanded = expand_template(raw_s, base_env)
        if "${" in raw_s and expanded == "":
            continue
        merged_env[str(k)] = expanded

    raw_cmd = cfg.get("launch_cmd") or []
    cmd = [expand_template(str(arg), merged_env) for arg in raw_cmd]
    if cmd:
        exe = cmd[0]
        if exe == "ti-server":
            override = merged_env.get("TI_SERVER_BIN", "").strip()
            if override:
                cmd[0] = override
            else:
                found = shutil.which("ti-server", path=merged_env.get("PATH"))
                if found:
                    cmd[0] = found
                else:
                    local_rel = root / "target" / "release" / "ti-server"
                    if local_rel.is_file():
                        cmd[0] = str(local_rel)
    return cmd, merged_env


def infer_engram_enabled(cfg: dict[str, Any], launch_cmd: list[str] | None = None) -> bool:
    if isinstance(cfg.get("engram_enabled"), bool):
        return bool(cfg["engram_enabled"])
    cmd = list(launch_cmd if launch_cmd is not None else (cfg.get("launch_cmd") or []))
    for idx, arg in enumerate(cmd):
        s = str(arg).strip()
        if s in ("--no-engram", "-lm=none", "--engram=none"):
            return False
        if s == "-lm" and idx + 1 < len(cmd) and str(cmd[idx + 1]).strip().lower() == "none":
            return False
    return True


def graceful_stop_process(proc: subprocess.Popen[Any] | None) -> None:
    if proc is not None and proc.poll() is None:
        try:
            proc.send_signal(2)  # SIGINT graceful drain
            proc.wait(timeout=30)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)


def export_to_frontier(
    res: dict[str, Any],
    frontier_path: Path,
    track: str,
    commit: str,
    status: str = "accepted",
    notes: str = "",
    render_md: bool = False,
) -> dict[str, Any]:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import frontier  # noqa: E402

    metrics, gates_ok = frontier.ledger_row_to_metrics(res)
    entry = frontier.record_entry(
        frontier_path=frontier_path,
        track=track,
        run=str(res.get("name", "unnamed")),
        commit=commit,
        status=status,
        metrics=metrics,
        gates_ok=gates_ok,
        model=str(res.get("model")) if res.get("model") else None,
        notes=notes,
        source="bench_export",
    )
    if render_md:
        rows = frontier.load_entries(frontier_path)
        md_path = frontier_path.with_suffix(".md")
        md_path.write_text(frontier.render_markdown(rows), encoding="utf-8")
    return entry


def log(*args: Any) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def looping(text: str, n: int = 8, thresh: float = 0.5) -> bool:
    words = text.split()
    grams = [tuple(words[i : i + n]) for i in range(max(0, len(words) - n))]
    return len(grams) > 50 and (1.0 - len(set(grams)) / len(grams)) > thresh


def build_needle_document(approx_tokens: int, seed: int, needles: int = 3) -> tuple[str, list[str]]:
    rng = random.Random(seed)
    n_words = max(32, int(approx_tokens / 1.12))
    words = [rng.choice(FILLER_WORDS) for _ in range(n_words)]
    codes = [
        "".join(rng.choices(string.ascii_uppercase + string.digits, k=8))
        for _ in range(needles)
    ]
    for i, code in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {i + 1} is {code}. ")
    head = f"[doc {seed}-{time.time_ns()}] "
    question = (
        "\n\nList every secret code number and its value that appears in the "
        "document above. Answer only with the codes."
    )
    return head + " ".join(words) + question, codes


def greedy_match_summary(a_txt: str, b_txt: str) -> dict[str, Any]:
    prefix = 0
    for ca, cb in zip(a_txt, b_txt):
        if ca != cb:
            break
        prefix += 1
    ratio = round(prefix / max(len(a_txt), len(b_txt), 1), 4)
    return {"exact": a_txt == b_txt and len(a_txt) > 0, "ratio": ratio, "chars": len(a_txt)}


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> str | None:
    exe = cmd[0]
    if not (os.path.isabs(exe) and os.path.exists(exe)) and not shutil.which(exe):
        return None
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return None


def _find_ipmitool() -> str | None:
    override = os.environ.get("IPMITOOL_BIN", "").strip()
    if override and os.path.isfile(override) and os.access(override, os.X_OK):
        return override
    return shutil.which("ipmitool")


def _eval_gpu_idle_readings(
    apps: str | None,
    gpu_state: str | None,
    max_vram_mib: float = IDLE_VRAM_MAX_MIB,
    max_util_pct: float = IDLE_UTIL_MAX_PCT,
) -> tuple[bool, str]:
    if apps:
        return False, f"GPU busy with compute apps: {apps}"
    if gpu_state:
        first = gpu_state.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 1:
            try:
                mib = float(parts[0])
                if mib >= max_vram_mib:
                    return False, f"GPU VRAM already allocated: {mib:.1f} MiB >= {max_vram_mib:.1f} MiB"
            except ValueError:
                pass
        if len(parts) >= 2:
            try:
                util = float(parts[1])
                if util >= max_util_pct:
                    return False, f"GPU utilization too high: {util:.1f}% >= {max_util_pct:.1f}%"
            except ValueError:
                pass
    return True, "ok"


def check_gpu_idle(
    max_vram_mib: float = IDLE_VRAM_MAX_MIB,
    max_util_pct: float = IDLE_UTIL_MAX_PCT,
) -> tuple[bool, str]:
    apps = _run_cmd(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"]
    )
    gpu_state = _run_cmd(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
    )
    return _eval_gpu_idle_readings(apps, gpu_state, max_vram_mib=max_vram_mib, max_util_pct=max_util_pct)


_NUMA_NODE_RE = re.compile(r"\bN(\d+)=(\d+)\b")
_NUMA_PAGESIZE_RE = re.compile(r"\bkernelpagesize_kB=(\d+)\b")
_NUMA_FILE_RE = re.compile(r"\bfile=(\S+)")
_NUMA_ANON_OR_DIRTY_RE = re.compile(r"\b(?:anon|dirty)=([1-9]\d*)\b")


def _is_readonly_elf_mapping(line: str, fpath: str) -> bool:
    if _NUMA_ANON_OR_DIRTY_RE.search(line):
        return False
    base = fpath.rsplit("/", 1)[-1].lower()
    if base.endswith(".so") or ".so." in base:
        return True
    if "." not in base and (
        "/bin/" in fpath
        or "/sbin/" in fpath
        or "/libexec/" in fpath
        or "/target/" in fpath
        or base.startswith("ti-")
    ):
        return True
    return False


def parse_numa_maps_text(text: str) -> dict[str, Any]:
    node_bytes: dict[int, int] = {}
    zone_b_spill_bytes = 0
    shared_so_n1_bytes = 0
    gguf_bytes = 0
    strata_bytes = 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        ps_match = _NUMA_PAGESIZE_RE.search(line)
        page_bytes = int(ps_match.group(1)) * 1024 if ps_match else 4096
        f_match = _NUMA_FILE_RE.search(line)
        fpath = f_match.group(1) if f_match else ""
        is_ro_elf = bool(fpath) and _is_readonly_elf_mapping(line, fpath)
        line_total_bytes = 0
        for nid_s, pages_s in _NUMA_NODE_RE.findall(line):
            nid = int(nid_s)
            b = int(pages_s) * page_bytes
            node_bytes[nid] = node_bytes.get(nid, 0) + b
            line_total_bytes += b
            if nid == 1:
                if is_ro_elf:
                    shared_so_n1_bytes += b
                else:
                    zone_b_spill_bytes += b
        if fpath and line_total_bytes > 0:
            fpath_l = fpath.lower()
            if fpath_l.endswith(".gguf"):
                gguf_bytes += line_total_bytes
            elif fpath_l.endswith(".strata"):
                strata_bytes += line_total_bytes

    gib = float(1024**3)
    zone_a_gib = round(node_bytes.get(0, 0) / gib, 3)
    zone_b_spill_gib = round(zone_b_spill_bytes / gib, 3)
    return {
        "available": True,
        "zone_a_gib": zone_a_gib,
        "zone_b_spill_gib": zone_b_spill_gib,
        "shared_so_n1_gib": round(shared_so_n1_bytes / gib, 3),
        "gguf_resident_gib": round(gguf_bytes / gib, 3),
        "strata_resident_gib": round(strata_bytes / gib, 3),
        "nodes_gib": {f"N{k}": round(v / gib, 3) for k, v in sorted(node_bytes.items())},
    }


def read_numa_maps(pid: int | None, numa_maps_path: Path | None = None) -> dict[str, Any]:
    if numa_maps_path is not None:
        if not numa_maps_path.is_file():
            return {"available": False, "error": f"numa_maps not found: {numa_maps_path}"}
        return parse_numa_maps_text(numa_maps_path.read_text(encoding="utf-8", errors="replace"))
    if pid is None:
        return {"available": False, "reason": "no_pid"}
    if not sys.platform.startswith("linux"):
        return {"available": False, "reason": f"non_linux:{sys.platform}"}
    p = Path(f"/proc/{pid}/numa_maps")
    if not p.is_file():
        return {"available": False, "error": f"missing {p}"}
    try:
        return parse_numa_maps_text(p.read_text(encoding="utf-8", errors="replace"))
    except OSError as exc:
        return {"available": False, "error": f"failed reading {p}: {exc}"}


def hardware_snapshot(server_pid: int | None = None) -> dict[str, Any]:
    snap: dict[str, Any] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    gpu_out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if gpu_out:
        parts = [p.strip() for p in gpu_out.splitlines()[0].split(",")]
        if len(parts) >= 8:

            def _f(v: str) -> float | str:
                try:
                    return float(v)
                except ValueError:
                    return v

            snap["gpu"] = {
                "name": parts[0],
                "temp_c": _f(parts[1]),
                "power_w": _f(parts[2]),
                "sm_mhz": _f(parts[3]),
                "mem_mhz": _f(parts[4]),
                "vram_used_mib": _f(parts[5]),
                "vram_total_mib": _f(parts[6]),
                "util_pct": _f(parts[7]),
            }

    ndctl_out = _run_cmd(["ndctl", "list", "-DH"])
    if ndctl_out:
        try:
            data = json.loads(ndctl_out)
            dimms = data if isinstance(data, list) else data.get("dimms", [])
            pmem_stats = []
            for d in dimms:
                h = d.get("health") or {}
                pmem_stats.append(
                    {
                        "dev": d.get("dev"),
                        "health": h.get("health_state"),
                        "media_temp_c": h.get("temperature_celsius"),
                        "ctrl_temp_c": h.get("controller_temperature_celsius"),
                    }
                )
            if pmem_stats:
                snap["optane_dimms"] = pmem_stats
                snap["optane_max_media_c"] = max((x["media_temp_c"] or 0) for x in pmem_stats)
                snap["optane_all_ok"] = all(x["health"] == "ok" for x in pmem_stats)
        except Exception:
            pass

    ipmi = _find_ipmitool()
    if ipmi:
        sdr = _run_cmd([ipmi, "sdr"], timeout=8.0)
        if sdr:
            dimm_temps = []
            for line in sdr.splitlines():
                if "P0_MC" in line and "_DIM_" in line:
                    m = re.search(r"\|\s*(\d+)\s+degrees\s+C", line)
                    if m:
                        dimm_temps.append(int(m.group(1)))
            if dimm_temps:
                snap["ddr4_dimm_max_c"] = max(dimm_temps)
                snap["ddr4_dimm_temps_c"] = dimm_temps

    if os.path.exists("/proc/meminfo"):
        mem: dict[str, float] = {}
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith(("MemTotal:", "MemAvailable:", "AnonHugePages:", "SwapTotal:")):
                    k, v = line.split(":", 1)
                    mem[k.rstrip(":")] = round(float(v.strip().split()[0]) / 1048576.0, 2)
            if "MemTotal" in mem and "MemAvailable" in mem:
                mem["UsedApproxGiB"] = round(mem["MemTotal"] - mem["MemAvailable"], 2)
            snap["ram_gib"] = mem
        except Exception:
            pass

    if server_pid and os.path.exists(f"/proc/{server_pid}/status"):
        try:
            for line in Path(f"/proc/{server_pid}/status").read_text(encoding="utf-8").splitlines():
                if line.startswith(("VmRSS:", "RssAnon:", "VmHWM:")):
                    k, v = line.split(":", 1)
                    snap[f"proc_{k.rstrip(':').lower()}_gib"] = round(float(v.strip().split()[0]) / 1048576.0, 2)
        except Exception:
            pass
    if server_pid is not None:
        numa = read_numa_maps(server_pid)
        if numa.get("available"):
            snap["numa"] = numa

    return snap


_PROM_KEY_RE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?$')
_PROM_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"')


def _parse_prom_key(key: str) -> tuple[str, dict[str, str]]:
    m = _PROM_KEY_RE.match(key.strip())
    if not m:
        return key, {}
    name = m.group(1)
    lbls_raw = m.group(2) or ""
    labels = {k: v for k, v in _PROM_LABEL_RE.findall(lbls_raw)}
    return name, labels


def scrape_metrics(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/metrics")
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            txt = resp.read().decode("utf-8", "replace")
        for line in txt.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 2:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    except Exception:
        pass
    return out


def metrics_delta(
    before: dict[str, float],
    after: dict[str, float],
    elapsed_s: float | None = None,
    numa_start: dict[str, Any] | None = None,
    numa_end: dict[str, Any] | None = None,
) -> dict[str, Any]:
    d = lambda k: max(0.0, after.get(k, 0.0) - before.get(k, 0.0))
    hits = d("ti_vram_expert_hits_total")
    misses = d("ti_cpu_expert_misses_total")
    hit_pct = round(100.0 * hits / (hits + misses), 2) if (hits + misses) > 0 else 0.0
    sd = d("ti_spec_draft_tokens_total")
    sa = d("ti_spec_accepted_tokens_total")
    sv = d("ti_spec_verify_steps_total")
    out: dict[str, Any] = {
        "vram_hit_pct": hit_pct,
        "vram_hits": int(hits),
        "cpu_misses": int(misses),
        "vcache_slots": int(after.get("ti_vcache_slots", 0.0)),
        "vcache_promotes": int(d("ti_vcache_promotes_total")),
        "spec_draft_tokens": int(sd),
        "spec_accepted_tokens": int(sa),
        "spec_verify_steps": int(sv),
        "spec_accept_rate_pct": round(100.0 * sa / sd, 2) if sd > 0 else 0.0,
        "engram_s": round(d("ti_phase_engram_us_total") / 1e6, 2),
        "attn_router_s": round(d("ti_phase_attn_router_us_total") / 1e6, 2),
        "cpu_moe_s": round(d("ti_phase_cpu_moe_us_total") / 1e6, 2),
        "gpu_moe_s": round(d("ti_phase_gpu_moe_us_total") / 1e6, 2),
        "up_post_s": round(d("ti_phase_up_post_us_total") / 1e6, 2),
        "head_s": round(d("ti_phase_head_us_total") / 1e6, 2),
        "decode_steps": int(d("ti_decode_steps_total")),
    }

    bytes_moved_delta: dict[str, float] = {}
    roofline_util: dict[str, float] = {}
    phase_us_delta: dict[str, float] = {}
    r4_events_delta: dict[str, int] = {}
    vcache_ratio_gauge: float | None = None

    all_keys = sorted(set(before.keys()) | set(after.keys()))
    for k in all_keys:
        mname, labels = _parse_prom_key(k)
        v_after = after.get(k)
        if mname == "tiberius_infer_r4_hit_ratio" and v_after is not None:
            out["r4_hit_pct"] = round(max(0.0, min(100.0, v_after * 100.0)), 2)
        elif mname == "tiberius_infer_vcache_hit_ratio" and v_after is not None:
            vcache_ratio_gauge = max(0.0, min(1.0, v_after))
        elif mname == "tiberius_infer_bytes_moved_total":
            res_lbl = labels.get("resource")
            if res_lbl:
                bytes_moved_delta[res_lbl] = bytes_moved_delta.get(res_lbl, 0.0) + d(k)
        elif mname == "tiberius_infer_roofline_util_ratio" and v_after is not None:
            res_lbl = labels.get("resource")
            if res_lbl:
                roofline_util[res_lbl] = max(0.0, float(v_after))
        elif mname == "tiberius_infer_phase_us_total":
            ph_lbl = labels.get("phase")
            if ph_lbl:
                phase_us_delta[ph_lbl] = phase_us_delta.get(ph_lbl, 0.0) + d(k)
        elif mname == "tiberius_infer_component_us_total":
            comp_lbl = labels.get("component")
            if comp_lbl == "prefill_gpu_trunk":
                out["prefill_gpu_trunk_s"] = round(d(k) / 1e6, 4)
            elif comp_lbl == "decode_gpu_trunk":
                out["decode_gpu_trunk_s"] = round(d(k) / 1e6, 4)
        elif mname == "tiberius_infer_r4_events_total":
            kind_lbl = labels.get("kind")
            if kind_lbl:
                r4_events_delta[kind_lbl] = r4_events_delta.get(kind_lbl, 0) + int(d(k))
        elif mname == "tiberius_infer_pf20_d2d_promotes_total":
            out["pf20_d2d_promotes"] = out.get("pf20_d2d_promotes", 0) + int(d(k))
        elif mname == "tiberius_infer_ddio_mailbox_layers_total":
            out["ddio_mailbox_layers"] = out.get("ddio_mailbox_layers", 0) + int(d(k))

    if (hits + misses) == 0 and vcache_ratio_gauge is not None:
        out["vram_hit_pct"] = round(vcache_ratio_gauge * 100.0, 2)

    if phase_us_delta:
        out["phase_s"] = {ph: round(us / 1e6, 4) for ph, us in sorted(phase_us_delta.items())}
        if out["engram_s"] == 0.0 and "engram" in phase_us_delta:
            out["engram_s"] = round(phase_us_delta["engram"] / 1e6, 2)
        if out["cpu_moe_s"] == 0.0 and "cpu_moe" in phase_us_delta:
            out["cpu_moe_s"] = round(phase_us_delta["cpu_moe"] / 1e6, 2)

    if roofline_util:
        out["roofline_util_ratio"] = {r: round(v, 4) for r, v in sorted(roofline_util.items())}
        for r, v in sorted(roofline_util.items()):
            out[f"{r}_roofline_util_pct"] = round(v * 100.0, 2)

    if bytes_moved_delta:
        out["bytes_moved_gb"] = {r: round(b / 1e9, 4) for r, b in sorted(bytes_moved_delta.items())}
        if "optane_dax" in bytes_moved_delta:
            opt_bytes = bytes_moved_delta["optane_dax"]
            total_phase_s = sum(phase_us_delta.values()) / 1e6 if phase_us_delta else 0.0
            dur_s = elapsed_s if (elapsed_s is not None and elapsed_s > 0.0) else (total_phase_s if total_phase_s > 0.0 else None)
            if dur_s is not None:
                out["optane_read_gb_s"] = round((opt_bytes / 1e9) / dur_s, 3)
            elif opt_bytes == 0.0:
                out["optane_read_gb_s"] = 0.0

    if r4_events_delta:
        out["r4_events"] = r4_events_delta

    start_ok = isinstance(numa_start, dict) and bool(numa_start.get("available"))
    end_ok = isinstance(numa_end, dict) and bool(numa_end.get("available"))
    if start_ok or end_ok:
        zb_vals: list[float] = []
        if start_ok and isinstance(numa_start.get("zone_b_spill_gib"), (int, float)):
            zb_vals.append(float(numa_start["zone_b_spill_gib"]))
        if end_ok and isinstance(numa_end.get("zone_b_spill_gib"), (int, float)):
            zb_vals.append(float(numa_end["zone_b_spill_gib"]))
        if zb_vals:
            out["zone_b_spill_gib"] = round(max(zb_vals), 3)
        if end_ok and isinstance(numa_end.get("zone_a_gib"), (int, float)):
            out["zone_a_gib"] = round(float(numa_end["zone_a_gib"]), 3)
        if start_ok and end_ok:
            g0 = float(numa_start.get("gguf_resident_gib", 0.0))
            g1 = float(numa_end.get("gguf_resident_gib", 0.0))
            out["gguf_evicted_gib"] = round(max(0.0, g0 - g1), 3)
            out["gguf_resident_gib"] = round(g1, 3)
        elif end_ok:
            out["gguf_evicted_gib"] = round(float(numa_end.get("gguf_evicted_gib", 0.0)), 3)
            out["gguf_resident_gib"] = round(float(numa_end.get("gguf_resident_gib", 0.0)), 3)

    return out


class OpenAIClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 600.0,
    ):
        self.base = base_url.rstrip("/")
        self.base_url = self.base
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self, extra_headers: dict[str, str] | None = None) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        if extra_headers:
            h.update(extra_headers)
        return h

    def _req(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> urllib.request.Request:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        return urllib.request.Request(
            self.base + path,
            data=data,
            headers=self._headers(extra_headers),
        )

    def get_json(self, path: str, timeout: float = 10.0) -> dict[str, Any]:
        with urllib.request.urlopen(self._req(path), timeout=timeout) as resp:
            return json.loads(resp.read() or b"{}")

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=2.0) as resp:
                if resp.status != 200:
                    return False
                raw = resp.read()
                if raw:
                    try:
                        obj = json.loads(raw)
                        if isinstance(obj, dict) and obj.get("loaded") is False:
                            return False
                    except Exception:
                        pass
                return True
        except Exception:
            return False

    def healthy(self) -> tuple[bool, list[str]]:
        try:
            h = self.get_json("/health", timeout=5.0)
            if not h.get("loaded", True):
                return False, []
            models = [m.get("id", "") for m in (self.get_json("/v1/models", timeout=5.0).get("data") or [])]
            return bool(models), models
        except Exception:
            return False, []

    def models(self) -> dict[str, Any]:
        return self.get_json("/v1/models", timeout=15.0)

    def tokenize(self, content: str) -> list[int]:
        with urllib.request.urlopen(self._req("/tokenize", {"content": content}), timeout=30.0) as resp:
            return json.loads(resp.read().decode("utf-8")).get("tokens", [])

    def completion_greedy(self, prompt: str, n_predict: int = 32, n_probs: int = 5) -> dict[str, Any]:
        payload = {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "seed": 42,
            "n_probs": n_probs,
            "stream": False,
        }
        with urllib.request.urlopen(self._req("/completion", payload), timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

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
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": temperature,
        }
        if seed is not None:
            body["seed"] = seed
        elif temperature == 0.0:
            body["seed"] = 42
        if tools is not None:
            body["tools"] = tools
        if enable_thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        if ignore_eos:
            body["ignore_eos"] = True
        if extra:
            body.update(extra)

        req_timeout = self.timeout if timeout is None else timeout
        t0 = time.monotonic()
        t_first: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage: dict[str, Any] = {}
        timings: dict[str, Any] | None = None
        sse_chunks = 0

        with urllib.request.urlopen(self._req("/v1/chat/completions", body), timeout=req_timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                if not payload:
                    continue
                ev = json.loads(payload)
                if ev.get("usage"):
                    usage = ev["usage"]
                if ev.get("timings"):
                    timings = ev["timings"]
                for ch in ev.get("choices") or []:
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    c_piece = delta.get("content") or ""
                    r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    tc_list = delta.get("tool_calls") or []
                    if c_piece or r_piece or tc_list:
                        sse_chunks += 1
                        if t_first is None:
                            t_first = time.monotonic()
                    if c_piece:
                        content_parts.append(c_piece)
                    if r_piece:
                        reasoning_parts.append(r_piece)
                    for tc in tc_list:
                        idx = int(tc.get("index", 0))
                        entry = tool_calls_by_idx.setdefault(
                            idx,
                            {
                                "id": tc.get("id") or f"call_{idx}",
                                "type": tc.get("type") or "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]

        t_end = time.monotonic()
        ttft = (t_first - t0) if t_first is not None else (t_end - t0)
        gen_s = (t_end - t_first) if (t_first is not None and t_end > t_first) else 0.0
        ct = usage.get("completion_tokens")
        pt = usage.get("prompt_tokens")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        decode_tps: float | None = None
        if timings and timings.get("predicted_per_second"):
            decode_tps = float(timings["predicted_per_second"])
        elif isinstance(ct, int) and ct > 1 and gen_s > 0.0:
            decode_tps = (ct - 1) / gen_s
        tool_calls = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
        return {
            "ttft": ttft,
            "decode_tps": decode_tps,
            "completion_tokens": ct,
            "prompt_tokens": pt,
            "cached_tokens": cached,
            "sse_chunks": sse_chunks,
            "wall": t_end - t0,
            "t0": t0,
            "t_end": t_end,
            "finish_reason": finish_reason,
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "text": "".join(reasoning_parts) + "".join(content_parts),
            "tool_calls": tool_calls,
            "timings": timings,
        }

    def anthropic_stream(self, prompt: str, max_tokens: int = 32) -> dict[str, Any]:
        body = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "messages": [{"role": "user", "content": prompt}],
        }
        req = self._req("/v1/messages", body, extra_headers={"anthropic-version": "2023-06-01"})
        events: list[str] = []
        text_parts: list[str] = []
        with urllib.request.urlopen(req, timeout=min(self.timeout, 120.0)) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("event:"):
                    events.append(line[6:].strip())
                elif line.startswith("data:"):
                    payload = line[5:].strip()
                    if not payload or payload == "[DONE]":
                        continue
                    try:
                        obj = json.loads(payload)
                        d = obj.get("delta") or {}
                        if isinstance(d, dict) and d.get("text"):
                            text_parts.append(str(d["text"]))
                    except Exception:
                        pass
        text = "".join(text_parts).strip()
        has_message_start = "message_start" in events
        has_message_stop = "message_stop" in events
        ok = has_message_start and has_message_stop and len(text) > 0
        return {
            "ok": ok,
            "events": events[:16],
            "event_count": len(events),
            "has_message_start": has_message_start,
            "has_message_stop": has_message_stop,
            "text": text[:120],
        }


class MemWatch(threading.Thread):
    def __init__(
        self,
        pid: int | None,
        on_trip: Any,
        vram_cap_mib: float = VRAM_CAP_MIB,
        ram_cap_gib: float = RAM_CAP_GIB,
    ):
        super().__init__(daemon=True)
        self.pid = pid
        self.on_trip = on_trip
        self.vram_cap_mib = vram_cap_mib
        self.ram_cap_gib = ram_cap_gib
        self.peak_vram_mib = 0.0
        self.peak_rss_gib = 0.0
        self.peak_anon_gib = 0.0
        self.peak_used_ram_gib = 0.0
        self.tripped_reason: str | None = None
        self.stop_ev = threading.Event()

    def run(self) -> None:
        while not self.stop_ev.wait(2.0):
            gpu_used = _run_cmd(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                timeout=3.0,
            )
            if gpu_used:
                try:
                    mib = float(gpu_used.splitlines()[0].strip())
                    self.peak_vram_mib = max(self.peak_vram_mib, mib)
                    if mib > self.vram_cap_mib and not self.tripped_reason:
                        self.tripped_reason = f"VRAM {mib:.0f} MiB > {self.vram_cap_mib:.0f} MiB"
                        self.on_trip()
                except ValueError:
                    pass
            if self.pid and os.path.exists(f"/proc/{self.pid}/status"):
                try:
                    for line in Path(f"/proc/{self.pid}/status").read_text(encoding="utf-8").splitlines():
                        if line.startswith("VmRSS:"):
                            self.peak_rss_gib = max(self.peak_rss_gib, float(line.split()[1]) / 1048576.0)
                        elif line.startswith("RssAnon:"):
                            anon_gib = float(line.split()[1]) / 1048576.0
                            self.peak_anon_gib = max(self.peak_anon_gib, anon_gib)
                            if anon_gib > self.ram_cap_gib and not self.tripped_reason:
                                self.tripped_reason = f"RssAnon {anon_gib:.2f} GiB > {self.ram_cap_gib:.1f} GiB"
                                self.on_trip()
                except Exception:
                    pass
            if os.path.exists("/proc/meminfo"):
                try:
                    mt = ma = None
                    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                        if line.startswith("MemTotal:"):
                            mt = float(line.split()[1]) / 1048576.0
                        elif line.startswith("MemAvailable:"):
                            ma = float(line.split()[1]) / 1048576.0
                    if mt is not None and ma is not None:
                        used_gib = mt - ma
                        self.peak_used_ram_gib = max(self.peak_used_ram_gib, used_gib)
                        if used_gib > self.ram_cap_gib and not self.tripped_reason:
                            self.tripped_reason = f"SysRAM {used_gib:.2f} GiB > {self.ram_cap_gib:.1f} GiB"
                            self.on_trip()
                except Exception:
                    pass


def run_gates(
    client: Any,
    needle_contexts: list[int] | None = None,
    run_anthropic: bool = True,
    skip_greedy: bool = False,
    run_radix: bool = True,
    profile: str = "hy4",
) -> tuple[dict[str, Any], list[str]]:
    if profile not in ("hy4", "dsv41", "qwen4"):
        raise ValueError(f"unknown gate profile {profile!r}; expected 'hy4', 'dsv41', or 'qwen4'")

    contexts = list(needle_contexts or [])
    gates: dict[str, Any] = {}
    flags: list[str] = []

    if profile == "hy4":
        ok_health, models = client.healthy()
        gates["load"] = {"ok": ok_health, "models": models}
        if not ok_health:
            flags.append("GATE_LOAD_FAIL")
            return gates, flags

        r_chat = client.chat_stream(
            [{"role": "user", "content": "Reply with exactly the word: PONG"}],
            max_tokens=128,
            temperature=0.0,
        )
        chat_ok = ("PONG" in (r_chat["content"] + r_chat["text"]).upper()) and (
            r_chat["finish_reason"] in ("stop", None)
        )
        gates["chat"] = {
            "ok": chat_ok,
            "finish_reason": r_chat["finish_reason"],
            "ct": r_chat["completion_tokens"],
        }
        if not chat_ok:
            flags.append("GATE_CHAT_FAIL")

        r_think = client.chat_stream(
            [{"role": "user", "content": "What is 17 * 24? Think briefly and end with the final number."}],
            max_tokens=256,
            temperature=0.0,
        )
        has_ans = "408" in (r_think["content"] + r_think["text"])
        sep = bool(r_think["reasoning"].strip()) and bool(r_think["content"].strip())
        reasoning_ok = has_ans and sep
        gates["reasoning"] = {
            "ok": reasoning_ok,
            "separated": sep,
            "r_chars": len(r_think["reasoning"]),
            "c_chars": len(r_think["content"]),
        }
        if not reasoning_ok:
            flags.append("GATE_REASONING_FAIL")
    else:
        if hasattr(client, "models"):
            mids = [x["id"] for x in client.models().get("data", [])]
            ok_health = len(mids) > 0
        else:
            ok_health, mids = client.healthy()
        gates["load"] = {"ok": ok_health, "models": mids}
        if not ok_health:
            flags.append("GATE_LOAD_FAIL")
            return gates, flags

        rc = client.chat_stream(
            [{"role": "user", "content": "Reply with exactly HELLO."}],
            max_tokens=64,
            temperature=0.0,
            enable_thinking=False,
        )
        chat_ok = ("HELLO" in (rc["content"] + rc["text"]).upper()) and (
            rc["finish_reason"] in ("stop", None)
        )
        gates["chat"] = {
            "ok": chat_ok,
            "finish_reason": rc["finish_reason"],
            "ct": rc["completion_tokens"],
        }
        if not chat_ok:
            flags.append("GATE_CHAT_FAIL")

        think_toks = 512 if profile == "qwen4" else 256
        rr = client.chat_stream(
            [{"role": "user", "content": "What is 27 * 43? Show reasoning briefly then answer."}],
            max_tokens=think_toks,
            temperature=0.0,
            enable_thinking=True,
        )
        has_ans = "1161" in (rr["content"] + rr["text"])
        sep = bool(rr["reasoning"].strip()) and bool(rr["content"].strip())
        reasoning_ok = has_ans and sep
        gates["reasoning"] = {
            "ok": reasoning_ok,
            "separated": sep,
            "r_chars": len(rr["reasoning"]),
            "c_chars": len(rr["content"]),
        }
        if not reasoning_ok:
            flags.append("GATE_REASONING_FAIL")

    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_secret",
                "description": "Retrieve the verification token for a key.",
                "parameters": {
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"],
                },
            },
        }
    ]
    secret = "TIBERIUS-7741"
    tool_kwargs: dict[str, Any] = {} if profile == "hy4" else {"enable_thinking": False}
    r_tc1 = client.chat_stream(
        [{"role": "user", "content": "Call lookup_secret with key='alpha' and report the exact token returned."}],
        max_tokens=256,
        temperature=0.0,
        tools=tools,
        **tool_kwargs,
    )
    tc_ok = False
    tc_detail: dict[str, Any] = {"called": False, "round_trip": False}
    if r_tc1["tool_calls"]:
        tc = r_tc1["tool_calls"][0]
        tc_detail["called"] = True
        tc_detail["name"] = tc["function"]["name"]
        r_tc2 = client.chat_stream(
            [
                {"role": "user", "content": "Call lookup_secret with key='alpha' and report the exact token returned."},
                {"role": "assistant", "content": r_tc1["content"] or None, "tool_calls": r_tc1["tool_calls"]},
                {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps({"token": secret})},
            ],
            max_tokens=128,
            temperature=0.0,
            tools=tools,
            **tool_kwargs,
        )
        tc_detail["round_trip"] = secret in (r_tc2["content"] + r_tc2["text"])
        tc_ok = tc_detail["round_trip"]
    else:
        tc_detail["ct"] = r_tc1.get("completion_tokens")
        tc_detail["finish_reason"] = r_tc1.get("finish_reason")
        tc_detail["content_preview"] = (r_tc1.get("content") or "")[:160]
        tc_detail["reasoning_preview"] = (r_tc1.get("reasoning") or "")[:120]
    gates["tools"] = {"ok": tc_ok, **tc_detail}
    if not tc_ok:
        flags.append("GATE_TOOLS_FAIL")

    if run_anthropic:
        try:
            r_ant = client.anthropic_stream("Reply with OK.", max_tokens=32)
            ant_events = r_ant.get("events") or []
            has_message_start = bool(r_ant.get("has_message_start", "message_start" in ant_events))
            has_message_stop = bool(r_ant.get("has_message_stop", "message_stop" in ant_events))
            ant_ok = bool(r_ant.get("ok")) and has_message_start and has_message_stop
            r_ant = {**r_ant, "ok": ant_ok}
            gates["anthropic_sse"] = r_ant
            if not ant_ok:
                flags.append("GATE_ANTHROPIC_FAIL")
        except Exception as exc:
            gates["anthropic_sse"] = {"ok": False, "error": repr(exc)}
            flags.append("GATE_ANTHROPIC_FAIL")

    needle_results: list[dict[str, Any]] = []
    for idx, tgt in enumerate(contexts):
        tgt_int = int(tgt)
        prompt, codes = build_needle_document(tgt_int, seed=101 + idx, needles=3)
        if profile == "hy4":
            r_nd = client.chat_stream(
                [{"role": "user", "content": prompt}],
                max_tokens=256,
                temperature=0.0,
                extra={"reasoning_effort": "none"},
            )
        else:
            r_nd = client.chat_stream(
                [{"role": "user", "content": prompt}],
                max_tokens=256,
                temperature=0.0,
                enable_thinking=False,
            )
        found = sum(1 for c in codes if c in r_nd["text"])
        nd_ok = found == len(codes)
        needle_results.append(
            {
                "target_tokens": tgt_int,
                "prompt_tokens": r_nd["prompt_tokens"],
                "ttft_s": round(r_nd["ttft"], 3),
                "prefill_tps": round(r_nd["prompt_tokens"] / r_nd["ttft"], 1)
                if r_nd["prompt_tokens"] and r_nd["ttft"] > 0
                else None,
                "ct": r_nd["completion_tokens"],
                "finish_reason": r_nd["finish_reason"],
                "found": found,
                "total": len(codes),
                "ok": nd_ok,
            }
        )
        if not nd_ok:
            flags.append(f"GATE_NEEDLE_FAIL_{tgt_int}")
    gates["needles"] = needle_results

    if run_radix:
        shared_doc, _ = build_needle_document(1280, seed=909, needles=1)
        shared_prefix = [
            {"role": "system", "content": "You are a concise technical assistant."},
            {"role": "user", "content": shared_doc},
            {"role": "assistant", "content": "Understood. I have read the document."},
        ]
        radix_kwargs: dict[str, Any] = {} if profile == "hy4" else {"enable_thinking": False}
        r_cold = client.chat_stream(
            shared_prefix + [{"role": "user", "content": "Identify the secret code in 1 short phrase."}],
            max_tokens=32,
            temperature=0.0,
            **radix_kwargs,
        )
        r_warm = client.chat_stream(
            shared_prefix + [{"role": "user", "content": "Summarize in 1 sentence."}],
            max_tokens=32,
            temperature=0.0,
            **radix_kwargs,
        )
        radix_ok = (r_warm["cached_tokens"] or 0) > 0
        gates["radix_cache"] = {
            "ok": radix_ok,
            "cold_prompt_toks": r_cold["prompt_tokens"],
            "cold_wall_s": round(r_cold["wall"], 3),
            "warm_prompt_toks": r_warm["prompt_tokens"],
            "warm_cached_toks": r_warm["cached_tokens"],
            "warm_wall_s": round(r_warm["wall"], 3),
        }
        if not radix_ok:
            flags.append("GATE_RADIX_FAIL")

    if not skip_greedy:
        eq_prompt = PROMPTS[0]
        greedy_kwargs: dict[str, Any] = {} if profile == "hy4" else {"enable_thinking": False}
        r1 = client.chat_stream(
            [{"role": "user", "content": eq_prompt}],
            max_tokens=96,
            temperature=0.0,
            seed=42,
            **greedy_kwargs,
        )
        r2 = client.chat_stream(
            [{"role": "user", "content": eq_prompt}],
            max_tokens=96,
            temperature=0.0,
            seed=42,
            **greedy_kwargs,
        )
        gm = greedy_match_summary(r1["text"], r2["text"])
        gates["greedy_repeat"] = gm
        if not gm["exact"]:
            flags.append("GATE_GREEDY_DRIFT")

    return gates, flags


def apply_final_health_checks(
    res: dict[str, Any],
    flags: list[str],
    hw_end: dict[str, Any],
    vram_cap_mib: float = VRAM_CAP_MIB,
    ram_cap_gib: float = RAM_CAP_GIB,
    allow_missing_thermals: bool = False,
) -> bool:
    gpu_end = hw_end.get("gpu")
    hw_vram = gpu_end.get("vram_used_mib") if isinstance(gpu_end, dict) else None
    cur_vram = res.get("peak_vram_mib")
    vram_vals = [
        float(v)
        for v in (cur_vram, hw_vram)
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    if vram_vals:
        peak_vram = round(max(vram_vals), 1)
        res["peak_vram_mib"] = peak_vram
        if peak_vram > vram_cap_mib:
            flags.append("VRAM_CAP_EXCEEDED")

    ram_end = hw_end.get("ram_gib")
    hw_ram = ram_end.get("UsedApproxGiB") if isinstance(ram_end, dict) else None
    cur_ram = res.get("peak_sys_ram_gib")
    ram_vals = [
        float(v)
        for v in (cur_ram, hw_ram)
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    if ram_vals:
        peak_ram = round(max(ram_vals), 2)
        res["peak_sys_ram_gib"] = peak_ram
        if peak_ram > ram_cap_gib:
            flags.append("RAM_CAP_EXCEEDED")

    offline_ok = allow_missing_thermals or bool(res.get("offline")) or bool(res.get("dry_run"))

    opt_c = hw_end.get("optane_max_media_c")
    if isinstance(opt_c, (int, float)) and not isinstance(opt_c, bool):
        if float(opt_c) >= OPTANE_WARN_C:
            flags.append(f"THERMAL_OPTANE_{opt_c}C")
    elif not offline_ok:
        flags.append("THERMAL_OPTANE_MISSING")

    if hw_end.get("optane_all_ok") is False:
        flags.append("OPTANE_HEALTH_FAIL")

    dimm_c = hw_end.get("ddr4_dimm_max_c")
    if isinstance(dimm_c, (int, float)) and not isinstance(dimm_c, bool):
        if float(dimm_c) >= DIMM_WARN_C:
            flags.append(f"THERMAL_DIMM_{dimm_c}C")
    elif not offline_ok:
        flags.append("THERMAL_DIMM_MISSING")

    bad_flag = any(
        f.startswith(("GATE_", "THERMAL_", "ERROR:", "MEM_CAP"))
        or f in (
            "LOOP",
            "REQ_FAIL",
            "VRAM_CAP_EXCEEDED",
            "RAM_CAP_EXCEEDED",
            "OPTANE_HEALTH_FAIL",
            "OPTANE_THERMAL_OR_HEALTH",
        )
        for f in flags
    )
    ok = (res.get("error") is None) and (res.get("ok") is not False) and (not bad_flag)
    res["ok"] = ok
    res["flags"] = sorted(set(flags))
    return ok


def capture_oracle(
    base_url: str,
    out_path: Path,
    model: str,
    prompts: list[dict[str, Any]] | None = None,
) -> int:
    client = OpenAIClient(base_url, model)
    specs = ORACLE_PROMPTS if prompts is None else prompts
    items: list[dict[str, Any]] = []
    for spec in specs:
        if spec["kind"] == "completion":
            toks = client.tokenize(spec["prompt"])
            comp = client.completion_greedy(spec["prompt"], n_predict=32, n_probs=5)
            items.append(
                {
                    "id": spec["id"],
                    "prompt": spec["prompt"],
                    "prompt_tokens": toks,
                    "content": comp.get("content"),
                    "completion_probabilities": comp.get("completion_probabilities"),
                }
            )
        else:
            r = client.chat_stream(spec["messages"], max_tokens=64, temperature=0.0, enable_thinking=True)
            items.append(
                {
                    "id": spec["id"],
                    "messages": spec["messages"],
                    "reasoning": r["reasoning"],
                    "content": r["content"],
                    "prompt_tokens": r["prompt_tokens"],
                    "completion_tokens": r["completion_tokens"],
                }
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"captured": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, "items": items}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved oracle to {out_path} ({len(items)} items)")
    return 0


def is_lower_better_metric(metric: str) -> bool:
    m = metric.strip().lower()
    if m in (
        "ttft_short_ms",
        "startup_s",
        "kld_mean",
        "kld_p99",
        "zone_b_spill_gib",
        "gguf_evicted_gib",
        "optane_read_gb_s",
        "peak_vram_mib",
        "peak_sys_ram_gib",
    ):
        return True
    return m.endswith(("_ms", "_s", "_us")) or m.startswith(("ppl_", "kld_"))


def _infer_registered_track(row: dict[str, Any], tracks: dict[str, dict[str, Any]]) -> str:
    name_raw = str(row.get("name") or "").strip()
    if name_raw in tracks:
        return name_raw
    model_s = str(row.get("model") or "").lower()
    name_s = name_raw.lower()

    if "inkling" in model_s or "inkling" in name_s:
        return "inkling2-mini-iq3s-dspark" if "dspark" in name_s else "inkling2-mini-iq3s"
    if "glm-5.3-flash" in model_s or "glm53-flash" in model_s or "glm53-flash" in name_s or "glm-5.3-flash" in name_s:
        return "glm53-flash-iq4xs" if "iq4" in name_s else "glm53-flash-iq3s"
    if "glm-5.3" in model_s or "glm53" in model_s or "glm53" in name_s:
        return "glm53-iq2xxs"
    if "ergo" in model_s or "ergo" in name_s:
        return "ergo-iq2xxs-dspark"
    if "nemochonk" in model_s or "nemochonk" in name_s:
        if "flash" in model_s or "flash" in name_s or "422b" in model_s or "422b" in name_s:
            return "nemochonk-flash-mxfp4-mtp" if "mtp" in name_s else "nemochonk-flash-mxfp4"
        return "nemochonk-nano-mxfp4-mtp" if "mtp" in name_s else "nemochonk-nano-mxfp4"
    if "deepseek" in model_s or "dsv41" in model_s or "dsv41" in name_s:
        if "mxfp4" in name_s:
            return "dsv41-mxfp4-off"
        if "iq3s" in name_s:
            return "dsv41-iq3s-hybrid" if "hybrid" in name_s else "dsv41-iq3s-off"
        if "hybrid-ms4" in name_s:
            return "dsv41-http-hybrid-ms4"
        if "hybrid" in name_s:
            return "dsv41-http-hybrid"
        return "dsv41-http-off"
    if "qfn" in model_s or "qwen3.8" in model_s or "qfn" in name_s or "qwen3.8" in name_s:
        if "dflash2" in name_s:
            return "qfn-iq3s-dflash2"
        if "q6k" in name_s:
            return "qfn-q6k"
        if "iq4xs" in name_s:
            return "qfn-iq4xs"
        return "qfn-iq3s"
    if "qwen4" in model_s or "qwen4" in name_s:
        if "mtp" in name_s:
            return "qwen4-35b-iq3s-mtp"
        if "iq3xxs" in name_s:
            return "qwen4-35b-iq3xxs"
        return "qwen4-35b-iq3s"
    if "hy4" in model_s or "hy4" in name_s or "sq96" in name_s or "sq128" in name_s:
        if "sq96" in name_s:
            return "hy4-sq96-dfly2" if "dfly2" in name_s else "hy4-sq96-off"
        return "hy4-sq128-dfly2" if "dfly2" in name_s else "hy4-sq128-off"

    # Match exact registered model field if present in TRACKS
    if model_s:
        for tname, tspec in tracks.items():
            if str(tspec.get("model", "")).lower() == model_s:
                return tname

    raise ValueError(
        f"cannot infer registered track for model={row.get('model')!r} name={row.get('name')!r}; pass --track explicitly"
    )


def _row_metric_value(row: dict[str, Any], metric: str, track: str | None = None) -> float:
    if metric != "score":
        if metric in row and row[metric] is not None:
            return float(row[metric])
        for container in ("fidelity", "metrics"):
            sub = row.get(container)
            if isinstance(sub, dict) and metric in sub and sub[metric] is not None:
                return float(sub[metric])
        raise KeyError(f"metric {metric!r} missing from ledger row {row.get('name')!r}")
    raw_score = row.get("score")
    if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
        return float(raw_score)
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import frontier  # noqa: E402

    metrics, _ = frontier.ledger_row_to_metrics(row)
    eff_track = (track or str(row.get("track") or "")).strip()
    if not eff_track:
        eff_track = _infer_registered_track(row, frontier.TRACKS)
    computed = frontier.compute_score(eff_track, metrics)
    if computed is None:
        raise ValueError(f"cannot compute composite score for unknown track {eff_track!r}")
    return float(computed)


def _extract_thermal_readings(row: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    hw = row.get("hw_end")
    if not isinstance(hw, dict):
        return out
    for src, dst in (("optane_max_media_c", "optane_c"), ("ddr4_dimm_max_c", "ddr4_dimm_c")):
        val = hw.get(src)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out[dst] = float(val)
    gpu = hw.get("gpu")
    if isinstance(gpu, dict):
        gtemp = gpu.get("temp_c")
        if isinstance(gtemp, (int, float)) and not isinstance(gtemp, bool):
            out["gpu_c"] = float(gtemp)
    return out


def evaluate_ab(
    ledger_path: Path,
    ctl_a: str,
    cand: str,
    ctl_b: str,
    metric: str = "c1_decode",
    max_regress_pct: float = 3.0,
    track: str | None = None,
    max_drift_pct: float = 5.0,
    max_thermal_drift_c: float = 10.0,
) -> dict[str, Any]:
    rows: dict[str, dict[str, Any]] = {}
    for lineno, line in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        d = json.loads(line)
        run_name = str(d.get("name") or "")
        if not run_name:
            raise ValueError(f"{ledger_path}:{lineno}: missing run 'name'")
        if run_name in rows:
            raise ValueError(f"{ledger_path}:{lineno}: duplicate run name {run_name!r} in ledger")
        rows[run_name] = d
    ra, rc, rb = rows[ctl_a], rows[cand], rows[ctl_b]
    control_errors: list[str] = []
    if not bool(ra.get("ok")):
        control_errors.append(f"ctl_a {ctl_a!r} failed gates/health (ok={ra.get('ok')!r})")
    if not bool(rb.get("ok")):
        control_errors.append(f"ctl_b {ctl_b!r} failed gates/health (ok={rb.get('ok')!r})")

    lower_is_better = is_lower_better_metric(metric)
    va = _row_metric_value(ra, metric, track=track)
    vc = _row_metric_value(rc, metric, track=track)
    vb = _row_metric_value(rb, metric, track=track)
    beats_both = (vc < va and vc < vb) if lower_is_better else (vc > va and vc > vb)

    mid = (va + vb) / 2.0
    ctl_drift_pct = round((abs(vb - va) / abs(mid) * 100.0) if mid != 0.0 else 0.0, 2)
    drift_exceeded = False
    if ctl_drift_pct > max_drift_pct:
        drift_exceeded = True
        control_errors.append(
            f"ctl_a vs ctl_b metric drift {ctl_drift_pct:.2f}% > {max_drift_pct:.2f}% ({va} vs {vb})"
        )

    th_a = _extract_thermal_readings(ra)
    th_b = _extract_thermal_readings(rb)
    thermal_delta: dict[str, float] = {}
    for tk in sorted(set(th_a.keys()) & set(th_b.keys())):
        td = round(th_b[tk] - th_a[tk], 1)
        thermal_delta[f"{tk}_delta"] = td
        if abs(td) > max_thermal_drift_c:
            drift_exceeded = True
            control_errors.append(
                f"ctl_a vs ctl_b thermal drift {tk} {td:+.1f}C exceeds +/-{max_thermal_drift_c:.1f}C"
            )

    regressions: list[str] = []
    for k, val_c in rc.items():
        if not isinstance(val_c, (int, float)) or isinstance(val_c, bool) or k == metric:
            continue
        if k.endswith("_ttft_ms") or k == "ttft_short_ms":
            for lbl, r_ctl in ((ctl_a, ra), (ctl_b, rb)):
                if isinstance(r_ctl.get(k), (int, float)) and not isinstance(r_ctl.get(k), bool) and r_ctl[k] > 0:
                    if (val_c - r_ctl[k]) / r_ctl[k] * 100.0 > max_regress_pct:
                        regressions.append(f"{k} regressed vs {lbl}: {val_c} > {r_ctl[k]}")
        elif k.endswith("_decode") or k.endswith("_aggregate") or (k.startswith("prefill_") and k[8:].isdigit()):
            for lbl, r_ctl in ((ctl_a, ra), (ctl_b, rb)):
                if isinstance(r_ctl.get(k), (int, float)) and not isinstance(r_ctl.get(k), bool) and r_ctl[k] > 0:
                    if (r_ctl[k] - val_c) / r_ctl[k] * 100.0 > max_regress_pct:
                        regressions.append(f"{k} regressed vs {lbl}: {val_c} < {r_ctl[k]}")

    accepted = beats_both and not regressions and not control_errors and bool(rc.get("ok"))
    raw_delta_pct = round(((vc - mid) / abs(mid) * 100.0) if mid != 0.0 else 0.0, 2)
    imp_pct = round(-raw_delta_pct if lower_is_better else raw_delta_pct, 2)
    return {
        "accepted": accepted,
        "metric": metric,
        "direction": "lower_is_better" if lower_is_better else "higher_is_better",
        "ctl_a": va,
        "candidate": vc,
        "ctl_b": vb,
        "delta_vs_mean_ctl_pct": raw_delta_pct,
        "improvement_vs_mean_ctl_pct": imp_pct,
        "ctl_drift_pct": ctl_drift_pct,
        "thermal_delta": thermal_delta,
        "drift_exceeded": drift_exceeded,
        "regressions": regressions,
        "control_errors": control_errors,
    }


def show_ledger(path: Path) -> int:
    if not path.exists():
        print(f"No ledger at {path}", file=sys.stderr)
        return 1
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    cols = [
        ("c1_decode", ("c1_decode",)),
        ("c4_aggregate", ("c4_aggregate",)),
        ("c8_aggregate", ("c8_aggregate",)),
        ("prefill_4096", ("prefill_4096",)),
        ("prefill_32k", ("prefill_32000", "prefill_32768")),
        ("ttft_short_ms", ("ttft_short_ms",)),
        ("peak_vram_mib", ("peak_vram_mib",)),
    ]
    print("name".ljust(24) + "".join(lbl[:13].rjust(14) for lbl, _ in cols) + "  ok     flags")
    for d in rows:
        parts = []
        for _, keys in cols:
            val = "-"
            for k in keys:
                if d.get(k) is not None:
                    val = str(d[k])
                    break
            parts.append(val[:13].rjust(14))
        vals = "".join(parts)
        print(f"{d.get('name', '?')[:24].ljust(24)}{vals}  {'PASS' if d.get('ok') else 'FAIL':<5}  {','.join(d.get('flags', []))}")
    return 0


def _self_test() -> int:
    assert looping("alpha beta gamma delta epsilon zeta eta theta " * 20) is True
    assert looping(" ".join(f"w{i}" for i in range(120))) is False

    doc, codes = build_needle_document(200, seed=7, needles=3)
    assert len(codes) == 3 and all(c in doc for c in codes), (doc[:80], codes)

    g_eq = greedy_match_summary("exact match", "exact match")
    assert g_eq["exact"] is True and g_eq["ratio"] == 1.0, g_eq
    g_diff = greedy_match_summary("hello world", "hello there")
    assert g_diff["exact"] is False and 0.4 < g_diff["ratio"] < 0.7, g_diff

    assert _eval_gpu_idle_readings("", "12, 0")[0] is True
    assert _eval_gpu_idle_readings("1234, ti-server, 20000", "12, 0")[0] is False
    assert _eval_gpu_idle_readings("", "50, 0")[0] is False
    assert _eval_gpu_idle_readings("", "12, 5")[0] is False

    m = metrics_delta(
        {
            "ti_vram_expert_hits_total": 100.0,
            "ti_cpu_expert_misses_total": 50.0,
            'tiberius_infer_bytes_moved_total{engine="dsv41",resource="optane_dax"}': 1_000_000_000.0,
            'tiberius_infer_bytes_moved_total{engine="dsv41",resource="ddr4"}': 2_000_000_000.0,
            'tiberius_infer_phase_us_total{engine="dsv41",phase="cpu_moe"}': 500_000.0,
            'tiberius_infer_phase_us_total{engine="dsv41",phase="engram"}': 100_000.0,
            'tiberius_infer_r4_events_total{engine="dsv41",kind="hit"}': 10.0,
            'tiberius_infer_pf20_d2d_promotes_total{engine="dsv41"}': 5.0,
            'tiberius_infer_ddio_mailbox_layers_total{engine="dsv41"}': 40.0,
        },
        {
            "ti_vram_expert_hits_total": 300.0,
            "ti_cpu_expert_misses_total": 150.0,
            'tiberius_infer_r4_hit_ratio{engine="qwen4"}': 0.875,
            'tiberius_infer_bytes_moved_total{engine="dsv41",resource="optane_dax"}': 11_000_000_000.0,
            'tiberius_infer_bytes_moved_total{engine="dsv41",resource="ddr4"}': 22_000_000_000.0,
            'tiberius_infer_roofline_util_ratio{engine="dsv41",resource="optane_dax"}': 0.42,
            'tiberius_infer_roofline_util_ratio{engine="dsv41",resource="ddr4"}': 0.81,
            'tiberius_infer_phase_us_total{engine="dsv41",phase="cpu_moe"}': 2_500_000.0,
            'tiberius_infer_phase_us_total{engine="dsv41",phase="engram"}': 600_000.0,
            'tiberius_infer_r4_events_total{engine="dsv41",kind="hit"}': 90.0,
            'tiberius_infer_pf20_d2d_promotes_total{engine="dsv41"}': 21.0,
            'tiberius_infer_ddio_mailbox_layers_total{engine="dsv41"}': 440.0,
        },
        elapsed_s=2.0,
    )
    assert m["vram_hit_pct"] == 66.67 and m["r4_hit_pct"] == 87.5, m
    assert m["optane_read_gb_s"] == 5.0 and m["bytes_moved_gb"]["optane_dax"] == 10.0, m
    assert m["roofline_util_ratio"]["ddr4"] == 0.81 and m["ddr4_roofline_util_pct"] == 81.0, m
    assert m["phase_s"]["cpu_moe"] == 2.0 and m["phase_s"]["engram"] == 0.5, m
    assert m["r4_events"]["hit"] == 80, m
    assert m["pf20_d2d_promotes"] == 16 and m["ddio_mailbox_layers"] == 400, m

    # NUMA maps parsing & eviction delta
    numa_txt_start = "\n".join(
        [
            "7f000000 bind:0 anon=512 dirty=512 N0=512 kernelpagesize_kB=2048",
            "7f100000 default file=/data/models/dsv41.gguf mapped=524288 N0=524288 kernelpagesize_kB=4",
        ]
    )
    numa_txt_end = "\n".join(
        [
            "7f000000 bind:0 anon=512 dirty=512 N0=512 kernelpagesize_kB=2048",
            "7f100000 default file=/data/models/dsv41.gguf mapped=262144 N0=262144 kernelpagesize_kB=4",
            "7f200000 default anon=131072 N1=131072 kernelpagesize_kB=4",
        ]
    )
    n0 = parse_numa_maps_text(numa_txt_start)
    n1 = parse_numa_maps_text(numa_txt_end)
    assert n0["zone_a_gib"] == 3.0 and n0["zone_b_spill_gib"] == 0.0 and n0["gguf_resident_gib"] == 2.0, n0
    assert n1["zone_b_spill_gib"] == 0.5 and n1["gguf_resident_gib"] == 1.0, n1
    numa_txt_ro_so = "\n".join(
        [
            "7f000000 bind:0 anon=512 dirty=512 N0=512 kernelpagesize_kB=2048",
            "7f300000 default file=/usr/lib/libc.so.6 mapped=262144 N1=262144 kernelpagesize_kB=4",
            "7f350000 default file=/usr/lib/libcuda.so mapped=131072 N1=131072 kernelpagesize_kB=4",
            "00400000 default file=/usr/bin/ti-server mapped=131072 N1=131072 kernelpagesize_kB=4",
            "00500000 default file=/tmp/work/target/release/ti-server mapped=131072 anon=0 dirty=0 N1=131072 kernelpagesize_kB=4",
        ]
    )
    n_ro = parse_numa_maps_text(numa_txt_ro_so)
    assert n_ro["zone_b_spill_gib"] == 0.0 and n_ro["shared_so_n1_gib"] == 2.5, n_ro
    numa_txt_dirty_so = (
        numa_txt_ro_so
        + "\n7f380000 default file=/usr/lib/libc.so.6 anon=131072 dirty=131072 N1=131072 kernelpagesize_kB=4"
        + "\n00600000 default file=/usr/bin/ti-server anon=131072 dirty=131072 N1=131072 kernelpagesize_kB=4"
        + "\n7f400000 default file=/data/models/flash.gguf mapped=131072 N1=131072 kernelpagesize_kB=4"
    )
    n_dirty = parse_numa_maps_text(numa_txt_dirty_so)
    assert n_dirty["zone_b_spill_gib"] == 1.5 and n_dirty["shared_so_n1_gib"] == 2.5, n_dirty
    m_numa = metrics_delta({}, {}, numa_start=n0, numa_end=n1)
    assert m_numa["zone_b_spill_gib"] == 0.5 and m_numa["gguf_evicted_gib"] == 1.0, m_numa
    assert read_numa_maps(None)["available"] is False

    assert infer_engram_enabled({"launch_cmd": ["ti-server", "--gguf", "m.gguf"]}) is True
    assert infer_engram_enabled({"launch_cmd": ["ti-server", "-lm", "none"]}) is False
    assert infer_engram_enabled({"launch_cmd": ["ti-server", "--no-engram"]}) is False
    assert infer_engram_enabled({"engram_enabled": False, "launch_cmd": ["ti-server"]}) is False

    cli = OpenAIClient("http://127.0.0.1:8080/", "qwen3.8-flash-next", timeout=42.0)
    assert cli.base == "http://127.0.0.1:8080" and cli.base_url == cli.base and cli.timeout == 42.0

    # Score auto-track resolution across ALL registered track families (hy4, dsv41, qfn, qwen4, inkling2, glm53, ergo)
    qfn_score = _row_metric_value(
        {
            "name": "qfn-test",
            "model": "qwen3.8-flash-next",
            "c1_decode": 40.0,
            "c4_aggregate": 60.0,
            "prefill_4096": 1000.0,
            "prefill_32000": 800.0,
        },
        "score",
    )
    # dsv41 formula: 0.50*40 + 0.30*60 + 0.20*(0.5*50 + 0.5*40) = 20 + 18 + 9 = 47.0
    assert abs(qfn_score - 47.0) < 1e-6, f"unexpected qfn score: {qfn_score}"

    q4_score = _row_metric_value(
        {
            "name": "qwen4-test",
            "model": "qwen4-35b-a3b",
            "c1_decode": 100.0,
            "c4_aggregate": 200.0,
            "c8_aggregate": 300.0,
            "prefill_4096": 2000.0,
            "prefill_32000": 1600.0,
        },
        "score",
    )
    # hy4 formula: 0.45*100 + 0.25*200 + 0.15*300 + 0.15*(0.5*100 + 0.5*80) = 45 + 50 + 45 + 13.5 = 153.5
    assert abs(q4_score - 153.5) < 1e-6, f"unexpected qwen4 score: {q4_score}"

    # inkling2 uses hy4 formula; glm53 and ergo use dsv41 formula
    ink_score = _row_metric_value(
        {"name": "ink-1", "model": "inkling-2-mini", "c1_decode": 100.0, "c4_aggregate": 200.0, "c8_aggregate": 300.0, "prefill_4096": 2000.0, "prefill_32000": 1600.0},
        "score",
    )
    assert abs(ink_score - 153.5) < 1e-6, f"unexpected inkling2 score: {ink_score}"
    glm_score = _row_metric_value(
        {"name": "glm-1", "model": "glm-5.3-flash", "c1_decode": 40.0, "c4_aggregate": 60.0, "prefill_4096": 1000.0, "prefill_32000": 800.0},
        "score",
    )
    assert abs(glm_score - 47.0) < 1e-6, f"unexpected glm53 score: {glm_score}"
    ergo_score = _row_metric_value(
        {"name": "ergo-1", "model": "amazon-ergo", "c1_decode": 40.0, "c4_aggregate": 60.0, "prefill_4096": 1000.0, "prefill_32000": 800.0},
        "score",
    )
    assert abs(ergo_score - 47.0) < 1e-6, f"unexpected ergo score: {ergo_score}"
    nc_score = _row_metric_value(
        {"name": "nemochonk-nano-1", "model": "nemochonk-nano-95b-a7b", "c1_decode": 40.0, "c4_aggregate": 60.0, "prefill_4096": 1000.0, "prefill_32000": 800.0},
        "score",
    )
    assert abs(nc_score - 47.0) < 1e-6, f"unexpected nemochonk score: {nc_score}"
    try:
        _row_metric_value({"name": "mystery", "model": "unregistered-model", "c1_decode": 10.0}, "score")
        raise AssertionError("expected unknown model failure")
    except ValueError as exc:
        assert "cannot infer registered track" in str(exc), str(exc)

    with tempfile.TemporaryDirectory(prefix="bench_common_test_") as td:
        tmp = Path(td)
        cmd, env = resolve_launch_config(
            {
                "launch_cmd": ["ti-server", "--gguf", "${TI_QFN_GGUF:-/optane-pool/qfn.gguf}"],
                "env": {"TI_QWEN4_CPU_R4": "1", "OPT": "${EMPTY_VAR:-}"},
            },
            environ={"TI_SERVER_BIN": "/opt/bin/ti-server", "PATH": ""},
            repo_root=tmp,
        )
        assert cmd == ["/opt/bin/ti-server", "--gguf", "/optane-pool/qfn.gguf"], cmd
        assert env["TI_QWEN4_CPU_R4"] == "1" and "OPT" not in env, env

        lp = tmp / "ledger.jsonl"
        lp.write_text(
            "\n".join(
                [
                    json.dumps({"name": "a", "model": "qwen3.8-flash-next", "ok": True, "c1_decode": 35.0, "c4_aggregate": 50.0, "prefill_4096": 900.0, "prefill_32000": 750.0, "ttft_short_ms": 400.0, "startup_s": 20.0, "fidelity": {"kld_mean": 0.04}, "hw_end": {"optane_max_media_c": 68.0, "ddr4_dimm_max_c": 66.0}}),
                    json.dumps({"name": "c", "model": "qwen3.8-flash-next", "ok": True, "c1_decode": 42.0, "c4_aggregate": 58.0, "prefill_4096": 920.0, "prefill_32000": 760.0, "ttft_short_ms": 340.0, "startup_s": 16.0, "fidelity": {"kld_mean": 0.02}, "hw_end": {"optane_max_media_c": 69.0, "ddr4_dimm_max_c": 67.0}}),
                    json.dumps({"name": "c_slow", "model": "qwen3.8-flash-next", "ok": True, "c1_decode": 35.2, "c4_aggregate": 50.1, "prefill_4096": 902.0, "prefill_32000": 751.0, "ttft_short_ms": 450.0, "startup_s": 25.0, "fidelity": {"kld_mean": 0.06}, "hw_end": {"optane_max_media_c": 69.0, "ddr4_dimm_max_c": 67.0}}),
                    json.dumps({"name": "b", "model": "qwen3.8-flash-next", "ok": True, "c1_decode": 35.5, "c4_aggregate": 50.2, "prefill_4096": 905.0, "prefill_32000": 752.0, "ttft_short_ms": 405.0, "startup_s": 20.4, "fidelity": {"kld_mean": 0.041}, "hw_end": {"optane_max_media_c": 70.0, "ddr4_dimm_max_c": 68.0}}),
                    json.dumps({"name": "b_drift", "model": "qwen3.8-flash-next", "ok": True, "c1_decode": 30.0, "c4_aggregate": 50.2, "prefill_4096": 905.0, "prefill_32000": 752.0, "hw_end": {"optane_max_media_c": 70.0, "ddr4_dimm_max_c": 68.0}}),
                    json.dumps({"name": "b_hot", "model": "qwen3.8-flash-next", "ok": True, "c1_decode": 35.4, "c4_aggregate": 50.2, "prefill_4096": 905.0, "prefill_32000": 752.0, "hw_end": {"optane_max_media_c": 81.0, "ddr4_dimm_max_c": 68.0}}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        ab = evaluate_ab(lp, "a", "c", "b", "score")
        assert ab["accepted"] is True and ab["candidate"] > ab["ctl_a"] and ab["drift_exceeded"] is False, ab
        assert ab["thermal_delta"]["optane_c_delta"] == 2.0, ab

        # Lower-is-better metrics (ttft_short_ms, startup_s, kld_mean)
        for lower_m in ("ttft_short_ms", "startup_s", "kld_mean"):
            ab_ok = evaluate_ab(lp, "a", "c", "b", lower_m)
            assert ab_ok["accepted"] is True and ab_ok["direction"] == "lower_is_better" and ab_ok["improvement_vs_mean_ctl_pct"] > 0, (lower_m, ab_ok)
            ab_reg = evaluate_ab(lp, "a", "c_slow", "b", lower_m)
            assert ab_reg["accepted"] is False, (lower_m, ab_reg)

        # Excessive control drift (metric drift and thermal drift) MUST reject
        ab_drift = evaluate_ab(lp, "a", "c", "b_drift", "c1_decode")
        assert ab_drift["accepted"] is False and ab_drift["drift_exceeded"] is True and any("metric drift" in e for e in ab_drift["control_errors"]), ab_drift
        ab_th_drift = evaluate_ab(lp, "a", "c", "b_hot", "c1_decode")
        assert ab_th_drift["accepted"] is False and ab_th_drift["drift_exceeded"] is True and any("thermal drift" in e for e in ab_th_drift["control_errors"]), ab_th_drift
        assert show_ledger(lp) == 0

        numa_file = tmp / "numa_maps"
        numa_file.write_text(numa_txt_end, encoding="utf-8")
        rn = read_numa_maps(None, numa_maps_path=numa_file)
        assert rn["available"] is True and rn["zone_b_spill_gib"] == 0.5, rn

        class _MockAllProfileClient:
            def __init__(self, model_id: str, anthropic_resp: dict[str, Any] | None = None) -> None:
                self.model_id = model_id
                self.anthropic_resp = anthropic_resp
                self.recorded_messages: list[list[dict[str, Any]]] = []

            def healthy(self) -> tuple[bool, list[str]]:
                return True, [self.model_id]

            def models(self) -> dict[str, Any]:
                return {"data": [{"id": self.model_id}]}

            def anthropic_stream(self, prompt: str, max_tokens: int = 32) -> dict[str, Any]:
                if self.anthropic_resp is not None:
                    return dict(self.anthropic_resp)
                return {"ok": True, "events": ["message_start", "message_stop"], "text": "OK"}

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
                self.recorded_messages.append([dict(m) for m in messages])
                base = {
                    "ttft": 0.05,
                    "decode_tps": 40.0,
                    "completion_tokens": 16,
                    "prompt_tokens": 32,
                    "cached_tokens": 0,
                    "sse_chunks": 16,
                    "wall": 0.4,
                    "t0": 0.0,
                    "t_end": 0.4,
                    "finish_reason": "stop",
                    "content": "",
                    "reasoning": "",
                    "text": "",
                    "tool_calls": [],
                    "timings": None,
                }
                last = str(messages[-1].get("content") or "")
                if "PONG" in last:
                    base.update(content="PONG", text="PONG")
                elif "HELLO" in last:
                    base.update(content="HELLO", text="HELLO")
                elif "17 * 24" in last:
                    base.update(reasoning="17*24=408", content="408", text="17*24=408408")
                elif "27 * 43" in last:
                    base.update(reasoning="27*43=1161", content="1161", text="27*43=11611161")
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
                    base.update(content="class LRUCache: pass", text="class LRUCache: pass")
                else:
                    base.update(content="ok", text="ok")
                return base

        for prof, mid in (("hy4", "hy4-flash"), ("dsv41", "deepseek-v4.1-flash"), ("qwen4", "qwen3.8-flash-next")):
            mock_cli = _MockAllProfileClient(mid)
            g, fl = run_gates(mock_cli, needle_contexts=[], run_anthropic=True, skip_greedy=False, run_radix=True, profile=prof)
            assert fl == [] and g["chat"]["ok"] and g["reasoning"]["ok"] and g["tools"]["ok"] and g["radix_cache"]["ok"] and g["greedy_repeat"]["exact"], (prof, g, fl)
            warm_indices = [
                i for i, msgs in enumerate(mock_cli.recorded_messages)
                if msgs and "Summarize in 1 sentence." in str(msgs[-1].get("content") or "")
            ]
            assert len(warm_indices) == 1 and warm_indices[0] >= 1, (prof, warm_indices)
            cold_msgs = mock_cli.recorded_messages[warm_indices[0] - 1]
            warm_msgs = mock_cli.recorded_messages[warm_indices[0]]
            assert [m["role"] for m in cold_msgs] == ["system", "user", "assistant", "user"], (prof, cold_msgs)
            assert [m["role"] for m in warm_msgs] == ["system", "user", "assistant", "user"], (prof, warm_msgs)
            assert cold_msgs[:3] == warm_msgs[:3], (prof, "radix prefix mismatch")
            assert cold_msgs[3]["content"] != warm_msgs[3]["content"], (prof, cold_msgs[3], warm_msgs[3])
            assert len(str(cold_msgs[1]["content"]).split()) >= 1024, (prof, len(str(cold_msgs[1]["content"]).split()))

        # Anthropic SSE with >20 content_block_delta events before message_stop (truncated events[:16] must still PASS)
        # and truncated stream without message_stop (must FAIL)
        delta_chunks = "".join(
            f'event: content_block_delta\ndata: {{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"{"OK" if i == 0 else "."}"}}}}\n\n'
            for i in range(22)
        )
        sse_long_ok = (
            'event: message_start\ndata: {"type":"message_start"}\n\n'
            'event: content_block_start\ndata: {"type":"content_block_start","index":0}\n\n'
            + delta_chunks
            + 'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
            + 'event: message_delta\ndata: {"type":"message_delta"}\n\n'
            + 'event: message_stop\ndata: {"type":"message_stop"}\n\n'
        ).encode("utf-8")
        sse_long_trunc = (
            'event: message_start\ndata: {"type":"message_start"}\n\n'
            'event: content_block_start\ndata: {"type":"content_block_start","index":0}\n\n'
            + delta_chunks
        ).encode("utf-8")

        orig_urlopen = urllib.request.urlopen
        try:
            urllib.request.urlopen = lambda req, timeout=None: io.BytesIO(sse_long_ok)  # type: ignore[assignment]
            r_ant_long = cli.anthropic_stream("Reply with OK.", max_tokens=32)
            assert r_ant_long["ok"] is True, r_ant_long
            assert r_ant_long["has_message_start"] is True and r_ant_long["has_message_stop"] is True, r_ant_long
            assert r_ant_long["event_count"] == 27 and len(r_ant_long["events"]) == 16, r_ant_long
            assert "message_stop" not in r_ant_long["events"], r_ant_long

            urllib.request.urlopen = lambda req, timeout=None: io.BytesIO(sse_long_trunc)  # type: ignore[assignment]
            r_ant_trunc = cli.anthropic_stream("Reply with OK.", max_tokens=32)
            assert r_ant_trunc["ok"] is False, r_ant_trunc
            assert r_ant_trunc["has_message_start"] is True and r_ant_trunc["has_message_stop"] is False, r_ant_trunc
            assert r_ant_trunc["event_count"] == 24 and len(r_ant_trunc["events"]) == 16, r_ant_trunc
        finally:
            urllib.request.urlopen = orig_urlopen  # type: ignore[assignment]

        g_long, fl_long = run_gates(
            _MockAllProfileClient("qwen3.8-flash-next", anthropic_resp=r_ant_long),
            needle_contexts=[],
            run_anthropic=True,
            skip_greedy=True,
            run_radix=False,
            profile="qwen4",
        )
        assert fl_long == [] and g_long["anthropic_sse"]["ok"] is True and g_long["anthropic_sse"]["has_message_stop"] is True, (g_long, fl_long)

        g_trunc, fl_trunc = run_gates(
            _MockAllProfileClient("qwen3.8-flash-next", anthropic_resp=r_ant_trunc),
            needle_contexts=[],
            run_anthropic=True,
            skip_greedy=True,
            run_radix=False,
            profile="qwen4",
        )
        assert g_trunc["anthropic_sse"]["ok"] is False and g_trunc["anthropic_sse"]["has_message_stop"] is False and "GATE_ANTHROPIC_FAIL" in fl_trunc, (g_trunc, fl_trunc)

        g_forged, fl_forged = run_gates(
            _MockAllProfileClient("qwen3.8-flash-next", anthropic_resp={**r_ant_trunc, "ok": True}),
            needle_contexts=[],
            run_anthropic=True,
            skip_greedy=True,
            run_radix=False,
            profile="qwen4",
        )
        assert g_forged["anthropic_sse"]["ok"] is False and "GATE_ANTHROPIC_FAIL" in fl_forged, (g_forged, fl_forged)

        g_legacy_bad, fl_legacy_bad = run_gates(
            _MockAllProfileClient("qwen3.8-flash-next", anthropic_resp={"ok": True, "events": ["message_start"], "text": "OK"}),
            needle_contexts=[],
            run_anthropic=True,
            skip_greedy=True,
            run_radix=False,
            profile="qwen4",
        )
        assert g_legacy_bad["anthropic_sse"]["ok"] is False and "GATE_ANTHROPIC_FAIL" in fl_legacy_bad, (g_legacy_bad, fl_legacy_bad)

        res_ok: dict[str, Any] = {"name": "ok", "peak_vram_mib": 20500.0, "peak_sys_ram_gib": 110.0}
        assert apply_final_health_checks(res_ok, [], {"gpu": {"vram_used_mib": 20900.0}, "ram_gib": {"UsedApproxGiB": 112.0}, "optane_max_media_c": 65.0, "optane_all_ok": True, "ddr4_dimm_max_c": 64.0}) is True
        assert res_ok["peak_sys_ram_gib"] == 112.0, res_ok

        res_ram: dict[str, Any] = {"name": "ram-cap", "peak_vram_mib": 20500.0, "peak_sys_ram_gib": 146.5}
        assert apply_final_health_checks(res_ram, [], {"optane_max_media_c": 65.0, "optane_all_ok": True, "ddr4_dimm_max_c": 64.0}) is False
        assert "RAM_CAP_EXCEEDED" in res_ram["flags"], res_ram

        res_miss_opt: dict[str, Any] = {"name": "miss-opt", "peak_vram_mib": 20500.0}
        assert apply_final_health_checks(res_miss_opt, [], {"ddr4_dimm_max_c": 64.0}) is False
        assert "THERMAL_OPTANE_MISSING" in res_miss_opt["flags"], res_miss_opt

        res_miss_dimm: dict[str, Any] = {"name": "miss-dimm", "peak_vram_mib": 20500.0}
        assert apply_final_health_checks(res_miss_dimm, [], {"optane_max_media_c": 65.0, "optane_all_ok": True}) is False
        assert "THERMAL_DIMM_MISSING" in res_miss_dimm["flags"], res_miss_dimm

        res_offline: dict[str, Any] = {"name": "offline-dry", "peak_vram_mib": 20500.0, "dry_run": True}
        assert apply_final_health_checks(res_offline, [], {}) is True

        res_bad: dict[str, Any] = {"name": "hot", "peak_vram_mib": 20500.0}
        assert apply_final_health_checks(res_bad, [], {"optane_max_media_c": 79.0, "optane_all_ok": True, "ddr4_dimm_max_c": 64.0}) is False

    print("bench_common self-test PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Shared benchmark primitives for tiberius-infer")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
