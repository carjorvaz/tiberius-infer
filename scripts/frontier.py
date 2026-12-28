#!/usr/bin/env python3
"""Frontier, Pareto, Decision Inbox, and loss-curve tracker for tiberius-infer hillclimbing.

Zero external dependencies (Python 3.9+ stdlib only).

Commands:
  check   Validate FRONTIER.jsonl schema, caps, fidelity gates, and monotonic non-regression.
  record  Append a verified run (or negative/rejected trial) to FRONTIER.jsonl.
  render  Deterministically regenerate FRONTIER.md from FRONTIER.jsonl.
  curve   Render ASCII frontier curves in terminal and/or interactive SVG/HTML (with 2D Pareto scatter).
  pareto  Compute Intelligence x Speed & quant-fidelity 2D Pareto frontier across tracks.
  tracks  Inspect the multi-model track registry (optionally as JSON).
  inbox   Build Paradigm §6 Superhuman-style Decision Inbox (CLI + keyboard-driven HTML).
  --self-test  Run isolated self-tests in a temporary directory.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import html
import io
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_FRONTIER = Path(__file__).resolve().parent.parent / "FRONTIER.jsonl"
DEFAULT_MARKDOWN = Path(__file__).resolve().parent.parent / "FRONTIER.md"
DEFAULT_GOAL = Path(__file__).resolve().parent.parent / "GOAL.md"

VRAM_CAP_MIB = 21504.0
SYS_RAM_CAP_GIB = 145.0
OPTANE_TEMP_CAP_C = 78.0
DDR4_DIMM_TEMP_CAP_C = 80.0
SCORE_EPSILON = 0.05
PPL_DELTA_EPSILON = 0.15
WATCHDOG_REQUIRED_SINCE = "2026-12-10"

VALID_STATUSES = ("baseline", "accepted", "rejected")

TRACKS: Dict[str, Dict[str, Any]] = {
    "hy4-sq128-off": {
        "model": "hy4-flash",
        "crate": "ti-hy4",
        "formula": "hy4",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "SQ-128",
        "require_engram": True,
        "ceiling_score": 42.785,
        "ceiling_desc": "c1=36.3, c4/c8=45.5, prefill=1100 tok/s (RTX 2080 Ti + 5-ch DDR4)",
        "label": "Hy4-Flash SQ-128 (draft=off)",
        "ref_quality_index": 68.0,
        "logit_cos_min": 0.97,
    },
    "hy4-sq128-dfly2": {
        "model": "hy4-flash",
        "crate": "ti-hy4",
        "formula": "hy4",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "SQ-128",
        "require_engram": True,
        "ceiling_score": 42.785,
        "ceiling_desc": "c1=36.3, c4/c8=45.5, prefill=1100 tok/s (base ceiling; spec lifts c1)",
        "label": "Hy4-Flash SQ-128 (dfly2 spec)",
        "ref_quality_index": 68.0,
        "logit_cos_min": 0.97,
    },
    "hy4-sq96-off": {
        "model": "hy4-flash",
        "crate": "ti-hy4",
        "formula": "hy4",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "SQ-96",
        "require_engram": True,
        "ceiling_score": 54.585,
        "ceiling_desc": "c1=47.1, c4/c8=59.1, prefill=1300 tok/s (RTX 2080 Ti + 5-ch DDR4)",
        "label": "Hy4-Flash SQ-96 (draft=off)",
        "ref_quality_index": 66.5,
        "logit_cos_min": 0.97,
    },
    "hy4-sq96-dfly2": {
        "model": "hy4-flash",
        "crate": "ti-hy4",
        "formula": "hy4",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "SQ-96",
        "require_engram": True,
        "ceiling_score": 54.585,
        "ceiling_desc": "c1=47.1, c4/c8=59.1, prefill=1300 tok/s (base ceiling; spec lifts c1)",
        "label": "Hy4-Flash SQ-96 (dfly2 spec)",
        "ref_quality_index": 66.5,
        "logit_cos_min": 0.97,
    },
    "dsv41-iq2xxs": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "IQ2_XXS",
        "require_engram": True,
        "ceiling_score": 54.500,
        "ceiling_desc": "c1=35.0, c4=70.0, prefill=1600 tok/s (RTX 2080 Ti + 5-ch DDR4 + Optane)",
        "label": "DeepSeek-V4.1-Flash IQ2_XXS (763B)",
        "ref_quality_index": 72.0,
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
    },
    "dsv41-http-off": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "IQ2_XXS",
        "require_engram": True,
        "ceiling_score": 54.500,
        "ceiling_desc": "c1=35.0, c4=70.0, prefill=1600 tok/s (live HTTP off-ms4)",
        "label": "DeepSeek-V4.1-Flash IQ2_XXS Live HTTP (off-ms4)",
        "ref_quality_index": 72.0,
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
    },
    "dsv41-http-hybrid": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "IQ2_XXS",
        "require_engram": True,
        "ceiling_score": 33.500,
        "ceiling_desc": "c1=35.0, prefill=1600 tok/s (live HTTP base ceiling; DSpark spec lifts c1, c4=n/a)",
        "label": "DeepSeek-V4.1-Flash IQ2_XXS Live HTTP (DSpark hybrid)",
        "ref_quality_index": 72.0,
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
    },
    "dsv41-http-hybrid-ms4": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "IQ2_XXS",
        "require_engram": True,
        "ceiling_score": 54.500,
        "ceiling_desc": "c1=35.0, c4=70.0, prefill=1600 tok/s (live HTTP DSpark hybrid-ms4)",
        "label": "DeepSeek-V4.1-Flash IQ2_XXS Live HTTP (DSpark hybrid-ms4)",
        "ref_quality_index": 72.0,
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
    },
    "dsv41-iq3s-off": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "IQ3_S",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 11.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: RTX 2080 Ti + ~100-115 GiB Zone-A _R4 + Optane DAX cold tail",
        "label": "DeepSeek-V4.1-Flash IQ3_S Optane DAX (off-ms4)",
        "ref_quality_index": 76.0,
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "dsv41-iq3s-hybrid": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "IQ3_S",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 11.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: IQ3_S Optane DAX + Zone-A _R4 + DSpark hybrid",
        "label": "DeepSeek-V4.1-Flash IQ3_S Optane DAX (DSpark hybrid)",
        "ref_quality_index": 76.0,
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "dsv41-1214-ud-iq3xxs-off": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "UD-IQ3_XXS",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 13.8,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 1214 UD-IQ3_XXS (217.4 GiB) + Q8_0 Engram (194.6 GiB) + pmem0 Tier-0 Zone-A _R4 (off-ms4)",
        "label": "DeepSeek-V4.1-Flash-1214 UD-IQ3_XXS + Q8_0 Engram (off-ms4)",
        "ref_quality_index": 76.5,
        "kld_max": 0.06,
        "ppl_delta_max_pct": 3.0,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "dsv41-1214-ud-iq3xxs-hybrid": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "UD-IQ3_XXS",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 13.8,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 1214 UD-IQ3_XXS + Q8_0 Engram + DSpark-1214-Q8_0 MXFP4_R4 hybrid (ms4)",
        "label": "DeepSeek-V4.1-Flash-1214 UD-IQ3_XXS + DSpark-Q8_0 (hybrid-ms4)",
        "ref_quality_index": 76.5,
        "kld_max": 0.06,
        "ppl_delta_max_pct": 3.0,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "dsv41-1214-iq2xxs-off": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "IQ2_XXS",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 13.8,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 1214 GSQ-RCO IQ2_XXS (100% VRAM + Zone-A _R4, 0% Optane MoE) + Q8_0 Engram (off-ms4)",
        "label": "DeepSeek-V4.1-Flash-1214 IQ2_XXS + Q8_0 Engram (H1 off-ms4)",
        "ref_quality_index": 73.5,
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
        "top1_agree_min": 75.0,
        "require_fidelity_metrics": True,
    },
    "dsv41-1214-iq2xxs-hybrid": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "IQ2_XXS",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 13.8,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 1214 GSQ-RCO IQ2_XXS (100% VRAM + Zone-A _R4) + Q8_0 Engram + DSpark-MRE-IQ2_XXS (hybrid c=1)",
        "label": "DeepSeek-V4.1-Flash-1214 IQ2_XXS + DSpark-MRE-IQ2_XXS (H1 hybrid)",
        "ref_quality_index": 73.5,
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
        "top1_agree_min": 75.0,
        "require_fidelity_metrics": True,
    },
    "dsv41-1214-iq2xxs-hybrid-ms4": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "IQ2_XXS",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 13.8,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 1214 GSQ-RCO IQ2_XXS (100% VRAM + Zone-A _R4) + Q8_0 Engram + DSpark-MRE-IQ2_XXS (hybrid-ms4)",
        "label": "DeepSeek-V4.1-Flash-1214 IQ2_XXS + DSpark-MRE-IQ2_XXS (H1 hybrid-ms4)",
        "ref_quality_index": 73.5,
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
        "top1_agree_min": 75.0,
        "require_fidelity_metrics": True,
    },
    "dsv41-mxfp4-off": {
        "model": "deepseek-v4.1-flash",
        "crate": "ti-dsv41",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "MXFP4",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 11.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: native MXFP4/IQ4_XS Optane DAX + Zone-A _R4",
        "label": "DeepSeek-V4.1-Flash MXFP4/IQ4_XS Optane DAX (off)",
        "ref_quality_index": 78.0,
        "kld_max": 0.03,
        "ppl_delta_max_pct": 1.5,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "qwen4-35b-iq3xxs": {
        "model": "qwen4-35b-a3b",
        "crate": "ti-qwen4",
        "formula": "hy4",
        "memory_tier": "pure-vram+optane-ngram",
        "quant_tier": "IQ3_XXS",
        "require_engram": True,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 100% VRAM MoE (13.07 GiB weights + Optane ngram-BF16, GDN+QSA)",
        "label": "Qwen4-35B-A3B GSQ-RCO IQ3_XXS (Pure VRAM)",
        "ref_quality_index": 62.5,
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "qwen4-35b-iq3s": {
        "model": "qwen4-35b-a3b",
        "crate": "ti-qwen4",
        "formula": "hy4",
        "memory_tier": "pure-vram+optane-ngram",
        "quant_tier": "IQ3_S",
        "require_engram": True,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 100% VRAM MoE (14.07 GiB weights + Optane ngram-BF16, GDN+QSA)",
        "label": "Qwen4-35B-A3B GSQ-RCO IQ3_S (Pure VRAM)",
        "ref_quality_index": 64.0,
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "qwen4-35b-iq3s-mtp": {
        "model": "qwen4-35b-a3b",
        "crate": "ti-qwen4",
        "formula": "hy4",
        "memory_tier": "pure-vram+optane-ngram",
        "quant_tier": "IQ3_S",
        "require_engram": True,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 100% VRAM MoE + Optane ngram-BF16 + native MTP spec",
        "label": "Qwen4-35B-A3B GSQ-RCO IQ3_S (MTP spec)",
        "ref_quality_index": 64.0,
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "qfn-q6k": {
        "model": "qwen3.8-flash-next",
        "crate": "ti-qwen4",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-ple",
        "quant_tier": "Q6_K",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 125B MoE Q6_K (92.3 GiB Zone-A _R4) + 50.7 GiB Optane PLE-Q8_0 (ti-qwen4)",
        "label": "Qwen3.8-Flash-Next (QFN) Q6_K",
        "ref_quality_index": 74.0,
        "kld_max": 0.02,
        "ppl_delta_max_pct": 1.0,
        "logit_cos_min": 0.99,
        "top1_agree_min": 90.0,
        "require_fidelity_metrics": True,
    },
    "qfn-iq4xs": {
        "model": "qwen3.8-flash-next",
        "crate": "ti-qwen4",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-ple",
        "quant_tier": "IQ4_XS",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 125B MoE IQ4_XS (59.8 GiB Zone-A _R4) + 50.7 GiB Optane PLE-Q8_0 (ti-qwen4)",
        "label": "Qwen3.8-Flash-Next (QFN) IQ4_XS",
        "ref_quality_index": 72.5,
        "kld_max": 0.04,
        "ppl_delta_max_pct": 2.0,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "qfn-iq3s": {
        "model": "qwen3.8-flash-next",
        "crate": "ti-qwen4",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-ple",
        "quant_tier": "IQ3_S",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 125B MoE IQ3_S (46.8 GiB Zone-A _R4) + 50.7 GiB Optane PLE-Q8_0 (ti-qwen4)",
        "label": "Qwen3.8-Flash-Next (QFN) IQ3_S",
        "ref_quality_index": 71.0,
        "kld_max": 0.11,
        "ppl_delta_max_pct": 5.0,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "qfn-iq3s-dflash2": {
        "model": "qwen3.8-flash-next",
        "crate": "ti-qwen4",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-ple",
        "quant_tier": "IQ3_S",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 125B MoE IQ3_S (46.8 GiB Zone-A _R4) + 50.7 GiB Optane PLE-Q8_0 + DFlash2 k=7 (ti-qwen4)",
        "label": "Qwen3.8-Flash-Next (QFN) IQ3_S (DFlash2 spec)",
        "ref_quality_index": 71.0,
        "kld_max": 0.11,
        "ppl_delta_max_pct": 5.0,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "inkling2-mini-iq3s": {
        "model": "inkling-2-mini",
        "crate": "ti-inkling2",
        "formula": "hy4",
        "memory_tier": "pure-vram",
        "quant_tier": "IQ3_S",
        "require_engram": False,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 26.4B looped MoE (L6-17 x3, 10.64 GiB IQ3_S) 100% VRAM resident",
        "label": "Inkling-2-Mini GSQ-RCO IQ3_S (Pure VRAM)",
        "ref_quality_index": 58.0,
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "inkling2-mini-iq3s-dspark": {
        "model": "inkling-2-mini",
        "crate": "ti-inkling2",
        "formula": "hy4",
        "memory_tier": "pure-vram",
        "quant_tier": "IQ3_S",
        "require_engram": False,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 26.4B looped MoE IQ3_S + bundled 0.32B DSpark spec (Pure VRAM)",
        "label": "Inkling-2-Mini GSQ-RCO IQ3_S (DSpark spec)",
        "ref_quality_index": 58.0,
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "glm53-flash-iq3s": {
        "model": "glm-5.3-flash",
        "crate": "ti-glm53",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a",
        "quant_tier": "IQ3_S",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 4.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 320B/18B active (KDA+LSA+mHC+MTP) GSQ-RCO 3.5b/IQ3_S (~0-1.5% Optane)",
        "label": "GLM-5.3-Flash GSQ-RCO/IQ3_S (Zone-A)",
        "ref_quality_index": 71.0,
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "glm53-flash-iq4xs": {
        "model": "glm-5.3-flash",
        "crate": "ti-glm53",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "IQ4_XS",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 6.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 320B/18B active (KDA+LSA+mHC+MTP) IQ4_XS (~3.5% Optane cold tail)",
        "label": "GLM-5.3-Flash IQ4_XS (3-Tier Optane)",
        "ref_quality_index": 73.0,
        "kld_max": 0.04,
        "ppl_delta_max_pct": 2.0,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "glm53-iq2xxs": {
        "model": "glm-5.3",
        "crate": "ti-glm53",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "IQ2_XXS",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 11.5,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 744B/40.6B active (Q4_K/Q5_K trunk + Zone-A _R4 + Optane DAX + MTP)",
        "label": "GLM-5.3 IQ2_XXS (3-Tier Optane)",
        "ref_quality_index": 77.0,
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
        "top1_agree_min": 70.0,
        "require_fidelity_metrics": True,
    },
    "glm53-exlr8-up1": {
        "model": "glm-5.3",
        "crate": "ti-glm53",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "EXLR8-UP1",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 13.8,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 744B/753B EXLR8 up1 (K6/K8 core + K4 routed + 5-DIMM Optane DAX + MTP)",
        "label": "GLM-5.3 EXLR8 up1 (4.0 bpw, 5-DIMM Optane)",
        "ref_quality_index": 77.0,
        "kld_max": 0.07,
        "ppl_delta_max_pct": 2.0,
        "logit_cos_min": 0.98,
        "top1_agree_min": 90.0,
        "require_fidelity_metrics": True,
    },
    "glm53-exlr8-bit332": {
        "model": "glm-5.3",
        "crate": "ti-glm53",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "EXLR8-BIT332",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 11.5,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 744B/753B EXLR8 bit332/340 (K6/K8 core + Hessian K3/K4 routed + Optane DAX + MTP)",
        "label": "GLM-5.3 EXLR8 bit332 (3.32 bpw, 3-Tier Optane)",
        "ref_quality_index": 77.0,
        "kld_max": 0.10,
        "ppl_delta_max_pct": 3.0,
        "logit_cos_min": 0.97,
        "top1_agree_min": 88.0,
        "require_fidelity_metrics": True,
    },
    "glm53-exlr8-hxh": {
        "model": "glm-5.3",
        "crate": "ti-glm53",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "EXLR8-HXH",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 11.5,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 744B/753B EXLR8 Tiberius HxH (K4 hot + Hessian K4/K3 Optane + K2 pmem0 + MTP)",
        "label": "GLM-5.3 EXLR8 Tiberius HxH (Tier-Aware Optane)",
        "ref_quality_index": 77.0,
        "kld_max": 0.09,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 89.0,
        "require_fidelity_metrics": True,
    },
    "glm53-exl3-mixedk": {
        "model": "glm-5.3",
        "crate": "ti-glm53",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "EXL3-MIXEDK",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 8.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 744B/753B Krishando FP8 core + mixed-K EXL3 (~189 GiB, 60%+ Zone-A + Optane DAX)",
        "label": "GLM-5.3 EXL3 Mixed-K (FP8 Core + 3-Tier Optane)",
        "ref_quality_index": 77.0,
        "kld_max": 0.12,
        "ppl_delta_max_pct": 4.5,
        "logit_cos_min": 0.96,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "ergo-iq2xxs-dspark": {
        "model": "amazon-ergo",
        "crate": "ti-ergo",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "IQ2_XXS",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 12.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 1.1T/54.9B ReLU^2 col-major W_down + Q4_K trunk + Ergo-dspark 5L (72C throttle)",
        "label": "Amazon Ergo IQ2_XXS + ReLU^2 + Ergo-dspark",
        "ref_quality_index": 80.0,
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
        "top1_agree_min": 70.0,
        "require_fidelity_metrics": True,
    },
    "nemochonk-nano-mxfp4": {
        "model": "nemochonk-nano-95b-a7b",
        "crate": "ti-nemochonk",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a",
        "quant_tier": "MXFP4",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 95B/7B active (wide-res + GDP + DSA-MQA + latent MoE) native MXFP4 VRAM + Zone-A _R4",
        "label": "NemoChonk-Nano-95B-A7B MXFP4 (draft=off)",
        "ref_quality_index": 73.5,
        "kld_max": 0.03,
        "ppl_delta_max_pct": 1.5,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "nemochonk-nano-mxfp4-mtp": {
        "model": "nemochonk-nano-95b-a7b",
        "crate": "ti-nemochonk",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a",
        "quant_tier": "MXFP4",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 95B/7B active native MXFP4 VRAM + Zone-A _R4 + built-in MTP spec",
        "label": "NemoChonk-Nano-95B-A7B MXFP4 (MTP spec)",
        "ref_quality_index": 73.5,
        "kld_max": 0.03,
        "ppl_delta_max_pct": 1.5,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "nemochonk-nano-mxfp4-mtp-nemosand": {
        "model": "nemochonk-nano-95b-a7b",
        "crate": "ti-nemochonk",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "MXFP4",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 95B/7B active native MXFP4 VRAM + Zone-A _R4 + MTP-3 + live 196.6B DSv4.1 FSDAX Engram Layer-1 M4-Sparse graft",
        "label": "NemoChonk-Nano-95B-A7B MXFP4 (MTP-3 + NemoSand 196.6B Engram)",
        "ref_quality_index": 73.5,
        "kld_max": 0.03,
        "ppl_delta_max_pct": 1.5,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "nemochonk-flash-mxfp4": {
        "model": "nemochonk-flash-422b-a24b",
        "crate": "ti-nemochonk",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "MXFP4",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 11.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 422B/24B active (wide-res + GDP + DSA-MQA + latent MoE) native MXFP4 3-Tier Optane DAX",
        "label": "NemoChonk-Flash-422B-A24B MXFP4 (draft=off)",
        "ref_quality_index": 78.0,
        "kld_max": 0.03,
        "ppl_delta_max_pct": 1.5,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "nemochonk-flash-mxfp4-mtp": {
        "model": "nemochonk-flash-422b-a24b",
        "crate": "ti-nemochonk",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-dax",
        "quant_tier": "MXFP4",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "optane_read_max_gb_s": 11.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 422B/24B active native MXFP4 3-Tier Optane DAX + built-in MTP spec",
        "label": "NemoChonk-Flash-422B-A24B MXFP4 (MTP spec)",
        "ref_quality_index": 78.0,
        "kld_max": 0.03,
        "ppl_delta_max_pct": 1.5,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "muse-glimmer-30b-q4k": {
        "model": "muse-glimmer-1.5-30b",
        "crate": "ti-muse",
        "formula": "dsv41",
        "memory_tier": "pure-vram",
        "quant_tier": "UD-Q4_K_XL",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 30B dense (3:1 SWA-2048/Full-NoPE + gated attn + dual-eps sandwich norms) 100% VRAM UD-Q4_K_XL",
        "label": "Muse-Glimmer-1.5-30B UD-Q4_K_XL (draft=off)",
        "ref_quality_index": 68.0,
        "kld_max": 0.03,
        "ppl_delta_max_pct": 1.5,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "muse-glimmer-30b-q4k-dflash2": {
        "model": "muse-glimmer-1.5-30b",
        "crate": "ti-muse",
        "formula": "dsv41",
        "memory_tier": "pure-vram",
        "quant_tier": "UD-Q4_K_XL",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 30B dense UD-Q4_K_XL + official 5-layer DFlash-2 Q4_0 speculative decode (100% VRAM)",
        "label": "Muse-Glimmer-1.5-30B UD-Q4_K_XL (DFlash-2 spec)",
        "ref_quality_index": 68.0,
        "kld_max": 0.03,
        "ppl_delta_max_pct": 1.5,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "muse-glimmer-30b-gsq-iq3s": {
        "model": "muse-glimmer-1.5-30b",
        "crate": "ti-muse",
        "formula": "dsv41",
        "memory_tier": "pure-vram",
        "quant_tier": "GSQ-RCO-IQ3_S",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 30B dense ISTA-DASLab GSQ-RCO-IQ3_S (10.00 GiB VRAM weights, host BF16 embd, up to 1M ctx)",
        "label": "Muse-Glimmer-1.5-30B GSQ-RCO-IQ3_S (draft=off)",
        "ref_quality_index": 68.0,
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "muse-glimmer-30b-gsq-iq3s-dflash2": {
        "model": "muse-glimmer-1.5-30b",
        "crate": "ti-muse",
        "formula": "dsv41",
        "memory_tier": "pure-vram",
        "quant_tier": "GSQ-RCO-IQ3_S",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 30B dense ISTA-DASLab GSQ-RCO-IQ3_S + 5-layer DFlash-2 Q4_K (11.52 GiB VRAM, coalesced MT<=16 verify)",
        "label": "Muse-Glimmer-1.5-30B GSQ-RCO-IQ3_S (DFlash-2 spec)",
        "ref_quality_index": 68.0,
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "muse-glimmer-30b-q4k-hermes-lora": {
        "model": "muse-glimmer-1.5-30b",
        "crate": "ti-muse",
        "formula": "dsv41",
        "memory_tier": "pure-vram",
        "quant_tier": "UD-Q4_K_XL",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 30B dense UD-Q4_K_XL + AtomicChat Hermes-Agent-LoRA r=32 (28.04 MiB FP16 VRAM, scale=0.625, 13 global full-attn layers)",
        "label": "Muse-Glimmer-1.5-30B UD-Q4_K_XL + Hermes-Agent-LoRA (r=32)",
        "ref_quality_index": 70.0,
        "kld_max": 0.03,
        "ppl_delta_max_pct": 1.5,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "hy41-flash-q5km-off": {
        "model": "hy4.1-flash",
        "crate": "ti-hy4",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "Q5_K_M",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: Hy4.1-flash 220B Q5_K_M (7.45 GiB dense + 98.1 GiB Zone-A/VRAM MoE, 0% Optane MoE) + 33.2 GiB IQ4_NL FSDAX Engram (draft=off)",
        "label": "Hy4.1-flash Q5_K_M + IQ4_NL Engram (draft=off)",
        "ref_quality_index": 72.0,
        "kld_max": 0.03,
        "ppl_delta_max_pct": 1.5,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "hy41-flash-q5km-dfly21": {
        "model": "hy4.1-flash",
        "crate": "ti-hy4",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "Q5_K_M",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: Hy4.1-flash 220B Q5_K_M + 33.2 GiB IQ4_NL FSDAX Engram + 0.49 GiB DFly2.1 Q4_K_M GGUF (fuse012 + rank-128 logit_correction)",
        "label": "Hy4.1-flash Q5_K_M + DFly2.1 (spec)",
        "ref_quality_index": 72.0,
        "kld_max": 0.03,
        "ppl_delta_max_pct": 1.5,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "hy41-flash-ista-q3ks-off": {
        "model": "hy4.1-flash",
        "crate": "ti-hy4",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "GSQ-RCO-Q3_K_S",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: ISTA-DASLab Hy4.1-flash 220B GSQ-RCO-Q3_K_S (63.95 GiB VRAM+Zone-A _R4, 0% Optane MoE) + FSDAX Engram (draft=off)",
        "label": "Hy4.1-flash ISTA GSQ-RCO Q3_K_S + Engram (draft=off)",
        "ref_quality_index": 72.0,
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "hy41-flash-ista-q3ks-dfly21": {
        "model": "hy4.1-flash",
        "crate": "ti-hy4",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "GSQ-RCO-Q3_K_S",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: ISTA-DASLab Hy4.1-flash 220B GSQ-RCO-Q3_K_S (63.95 GiB) + FSDAX Engram + 0.49 GiB DFly2.1 Q4_K_M GGUF (spec)",
        "label": "Hy4.1-flash ISTA GSQ-RCO Q3_K_S + DFly2.1 (spec)",
        "ref_quality_index": 72.0,
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
    "hy41-flash-ista-q2kxl-off": {
        "model": "hy4.1-flash",
        "crate": "ti-hy4",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "GSQ-RCO-Q2_K_XL",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: ISTA-DASLab Hy4.1-flash 220B GSQ-RCO-Q2_K_XL (54.88 GiB VRAM+Zone-A _R4, 0% Optane MoE) + FSDAX Engram (draft=off)",
        "label": "Hy4.1-flash ISTA GSQ-RCO Q2_K_XL + Engram (draft=off)",
        "ref_quality_index": 72.0,
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
        "top1_agree_min": 75.0,
        "require_fidelity_metrics": True,
    },
    "hy41-flash-ista-q2kxl-dfly21": {
        "model": "hy4.1-flash",
        "crate": "ti-hy4",
        "formula": "dsv41",
        "memory_tier": "vram+zone-a+optane-engram",
        "quant_tier": "GSQ-RCO-Q2_K_XL",
        "require_engram": True,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: ISTA-DASLab Hy4.1-flash 220B GSQ-RCO-Q2_K_XL (54.88 GiB) + FSDAX Engram + 0.49 GiB DFly2.1 Q4_K_M GGUF (spec)",
        "label": "Hy4.1-flash ISTA GSQ-RCO Q2_K_XL + DFly2.1 (spec)",
        "ref_quality_index": 72.0,
        "kld_max": 0.12,
        "ppl_delta_max_pct": 6.0,
        "logit_cos_min": 0.95,
        "top1_agree_min": 75.0,
        "require_fidelity_metrics": True,
    },
    "muse-glimmer-30b-q4k-hermes-lora-dflash2": {
        "model": "muse-glimmer-1.5-30b",
        "crate": "ti-muse",
        "formula": "dsv41",
        "memory_tier": "pure-vram",
        "quant_tier": "UD-Q4_K_XL",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: 30B dense UD-Q4_K_XL + AtomicChat Hermes-Agent-LoRA r=32 (2-stage FP16 VRAM, scale=0.625) + 5L DFlash-2 Q4_0 spec (100% VRAM)",
        "label": "Muse-Glimmer-1.5-30B UD-Q4_K_XL + Hermes-LoRA + DFlash-2",
        "ref_quality_index": 70.0,
        "kld_max": 0.03,
        "ppl_delta_max_pct": 1.5,
        "logit_cos_min": 0.98,
        "top1_agree_min": 85.0,
        "require_fidelity_metrics": True,
    },
    "ornith-15-35b-a3b-mtp": {
        "model": "ornith-1.5-35b-a3b",
        "crate": "ti-qwen4",
        "formula": "hy4",
        "memory_tier": "pure-vram",
        "quant_tier": "APEX-MTP-Compact",
        "require_engram": False,
        "zone_b_spill_max_gib": 0.0,
        "ceiling_score": None,
        "provisional": True,
        "ceiling_desc": "Provisional: Ornith-1.5-35B-A3B Qwen35Moe (40L 3:1 GDN+GQA, 256E top-8, 100% VRAM) + built-in Q8_0 MTP-1 spec",
        "label": "Ornith-1.5-35B-A3B APEX-MTP-Compact (MTP-1 spec)",
        "ref_quality_index": 66.0,
        "kld_max": 0.05,
        "ppl_delta_max_pct": 2.5,
        "logit_cos_min": 0.97,
        "top1_agree_min": 80.0,
        "require_fidelity_metrics": True,
    },
}


def _opt_float(metrics: Dict[str, Any], key: str) -> Optional[float]:
    val = metrics.get(key)
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    if not math.isfinite(fval):
        return None
    return fval


def effective_ppl_delta_pct(metrics: Dict[str, Any]) -> Optional[float]:
    delta = _opt_float(metrics, "ppl_delta_pct")
    if delta is not None:
        return delta
    ppl = _opt_float(metrics, "ppl_wikitext2")
    ref = _opt_float(metrics, "ppl_ref")
    if ppl is not None and ref is not None and ref > 0.0:
        return round(100.0 * (ppl - ref) / ref, 3)
    return None


def compute_fidelity_factor(metrics: Dict[str, Any]) -> Tuple[float, bool]:
    """Return (fidelity_factor in [0.0, 1.0], measured_flag).

    Formula:
      f_kld = exp(-2.0 * kld_mean)                      if kld_mean present else 1.0
      f_ppl = max(0.5, 1.0 - max(0.0, ppl_delta) / 20)  if ppl_delta present else 1.0
      fidelity_factor = min(1.0, f_kld * f_ppl)
    """
    kld = _opt_float(metrics, "kld_mean")
    ppl_delta = effective_ppl_delta_pct(metrics)
    measured = False
    f_kld = 1.0
    f_ppl = 1.0
    if kld is not None and kld >= 0.0:
        f_kld = math.exp(-2.0 * kld)
        measured = True
    if ppl_delta is not None:
        f_ppl = max(0.5, 1.0 - max(0.0, ppl_delta) / 20.0)
        measured = True
    return round(max(0.0, min(1.0, f_kld * f_ppl)), 4), measured


def compute_iq_speed(track: str, score: float, metrics: Dict[str, Any]) -> Dict[str, Any]:
    spec = TRACKS.get(track, {})
    ff, ff_measured = compute_fidelity_factor(metrics)
    q_idx = _opt_float(metrics, "quality_index")
    if q_idx is None:
        q_idx = _opt_float(spec, "ref_quality_index")
    c1 = _fnum(metrics, "c1_decode")
    eff_q = round(q_idx * ff, 2) if q_idx is not None else None
    iq_c1 = round((eff_q / 100.0) * c1, 3) if eff_q is not None else None
    iq_score = round((eff_q / 100.0) * float(score), 3) if eff_q is not None else None
    return {
        "fidelity_factor": ff,
        "fidelity_measured": ff_measured,
        "quality_index": q_idx,
        "eff_quality": eff_q,
        "iq_c1": iq_c1,
        "iq_score": iq_score,
    }


def compute_pareto(summary: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compute Intelligence x Speed and 2D Pareto dominance over (c1_decode, eff_quality)."""
    items: List[Dict[str, Any]] = []
    for track, info in summary.items():
        best = info["best"]
        m = best.get("metrics", {})
        spec = TRACKS.get(track, {})
        iq = compute_iq_speed(track, float(best["score"]), m)
        items.append(
            {
                "track": track,
                "model": best.get("model", spec.get("model", "unknown")),
                "crate": spec.get("crate", "-"),
                "quant_tier": m.get("quant_tier") or spec.get("quant_tier") or "-",
                "quant_bpw": _opt_float(m, "quant_bpw"),
                "memory_tier": spec.get("memory_tier", "-"),
                "run": best["run"],
                "commit": best["commit"],
                "score": float(best["score"]),
                "c1_decode": _fnum(m, "c1_decode"),
                "kld_mean": _opt_float(m, "kld_mean"),
                "ppl_delta_pct": effective_ppl_delta_pct(m),
                "logit_cos": _opt_float(m, "logit_cos"),
                "top1_agree_pct": _opt_float(m, "top1_agree_pct"),
                **iq,
                "pareto_optimal": None,
                "dominated_by": [],
            }
        )

    scored = [it for it in items if it["c1_decode"] > 0.0 and it["eff_quality"] is not None]
    for it in scored:
        doms: List[str] = []
        for other in scored:
            if other["track"] == it["track"]:
                continue
            if (
                other["c1_decode"] >= it["c1_decode"]
                and other["eff_quality"] >= it["eff_quality"]
                and (other["c1_decode"] > it["c1_decode"] or other["eff_quality"] > it["eff_quality"])
            ):
                doms.append(other["track"])
        it["dominated_by"] = sorted(doms)
        it["pareto_optimal"] = len(doms) == 0

    items.sort(
        key=lambda x: (
            0 if x["pareto_optimal"] is True else (1 if x["pareto_optimal"] is False else 2),
            -(x["iq_c1"] if x["iq_c1"] is not None else -1.0),
            -x["score"],
            x["track"],
        )
    )
    return items


def _fnum(metrics: Dict[str, Any], key: str) -> float:
    val = metrics.get(key)
    if val is None:
        return 0.0
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0.0
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        return 0.0
    return fval


def compute_score(track: str, metrics: Dict[str, Any]) -> Optional[float]:
    spec = TRACKS.get(track)
    if spec is None:
        return None
    formula = spec["formula"]
    c1 = _fnum(metrics, "c1_decode")
    c4 = _fnum(metrics, "c4_aggregate")
    c8 = _fnum(metrics, "c8_aggregate")
    p4k = _fnum(metrics, "prefill_4096")
    p32k = _fnum(metrics, "prefill_32000")
    if p32k == 0.0:
        p32k = _fnum(metrics, "prefill_32768")
    if formula == "hy4":
        raw = 0.45 * c1 + 0.25 * c4 + 0.15 * c8 + 0.15 * (0.5 * (p4k / 20.0) + 0.5 * (p32k / 20.0))
        return round(raw, 3)
    if formula == "dsv41":
        raw = 0.50 * c1 + 0.30 * c4 + 0.20 * (0.5 * (p4k / 20.0) + 0.5 * (p32k / 20.0))
        return round(raw, 3)
    return None


def load_entries(path: Path) -> List[Tuple[int, Dict[str, Any]]]:
    if not path.exists():
        raise FileNotFoundError(f"frontier file not found: {path}")
    out: List[Tuple[int, Dict[str, Any]]] = []
    text = path.read_text(encoding="utf-8")
    for idx, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{idx}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{idx}: expected JSON object")
        out.append((idx, obj))
    return out


def _validate_fidelity_metrics(
    prefix: str,
    run: str,
    status: Any,
    spec: Dict[str, Any],
    metrics: Dict[str, Any],
    require_fidelity: bool,
) -> List[str]:
    errs: List[str] = []

    def _check_num(key: str, lo: Optional[float] = None, hi: Optional[float] = None, strict_lo: bool = False) -> Optional[float]:
        if key not in metrics or metrics[key] is None:
            return None
        v = metrics[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            errs.append(f"{prefix}: metric '{key}' must be a finite number")
            return None
        fv = float(v)
        if lo is not None and ((strict_lo and fv <= lo) or (not strict_lo and fv < lo)):
            cmp_op = ">" if strict_lo else ">="
            errs.append(f"{prefix}: metric '{key}' must be {cmp_op} {lo} (got {fv})")
        if hi is not None and fv > hi:
            errs.append(f"{prefix}: metric '{key}' must be <= {hi} (got {fv})")
        return fv

    kld_mean = _check_num("kld_mean", lo=0.0)
    _check_num("kld_p99", lo=0.0)
    ppl = _check_num("ppl_wikitext2", lo=0.0, strict_lo=True)
    ppl_ref = _check_num("ppl_ref", lo=0.0, strict_lo=True)
    ppl_delta = _check_num("ppl_delta_pct")
    logit_cos = _check_num("logit_cos", lo=-1.0, hi=1.0)
    top1_agree = _check_num("top1_agree_pct", lo=0.0, hi=100.0)
    _check_num("quality_index", lo=0.0, hi=100.0)
    _check_num("quant_bpw", lo=0.0, strict_lo=True)
    _check_num("zone_b_spill_gib", lo=0.0)
    _check_num("gguf_evicted_gib", lo=0.0)
    _check_num("r4_hit_pct", lo=0.0, hi=100.0)
    _check_num("optane_read_gb_s", lo=0.0)

    if "quant_tier" in metrics and metrics["quant_tier"] is not None:
        if not isinstance(metrics["quant_tier"], str) or not metrics["quant_tier"].strip():
            errs.append(f"{prefix}: metric 'quant_tier' must be a non-empty string")

    if ppl is not None and ppl_ref is not None and ppl_delta is not None:
        expected_delta = 100.0 * (ppl - ppl_ref) / ppl_ref
        if abs(ppl_delta - expected_delta) > PPL_DELTA_EPSILON:
            errs.append(
                f"{prefix}: ppl_delta_pct {ppl_delta:.3f}% != computed {expected_delta:.3f}% "
                f"from ppl_wikitext2={ppl} and ppl_ref={ppl_ref}"
            )

    if status != "accepted":
        return errs

    eff_ppl_delta = ppl_delta
    if eff_ppl_delta is None and ppl is not None and ppl_ref is not None:
        eff_ppl_delta = 100.0 * (ppl - ppl_ref) / ppl_ref

    kld_max = spec.get("kld_max")
    if kld_mean is not None and kld_max is not None and kld_mean > float(kld_max):
        errs.append(
            f"{prefix}: accepted run {run!r} breaches quant-fidelity KLD cap ({kld_mean:.4f} > {float(kld_max):.4f})"
        )

    ppl_max = spec.get("ppl_delta_max_pct")
    if eff_ppl_delta is not None and ppl_max is not None and eff_ppl_delta > float(ppl_max):
        errs.append(
            f"{prefix}: accepted run {run!r} breaches quant-fidelity PPL delta cap "
            f"({eff_ppl_delta:.2f}% > {float(ppl_max):.2f}%)"
        )

    cos_min = spec.get("logit_cos_min")
    if logit_cos is not None and cos_min is not None and logit_cos < float(cos_min):
        errs.append(
            f"{prefix}: accepted run {run!r} breaches logit cosine floor ({logit_cos:.4f} < {float(cos_min):.4f})"
        )

    top1_min = spec.get("top1_agree_min")
    if top1_agree is not None and top1_min is not None and top1_agree < float(top1_min):
        errs.append(
            f"{prefix}: accepted run {run!r} breaches top-1 agreement floor ({top1_agree:.1f}% < {float(top1_min):.1f}%)"
        )

    if require_fidelity or bool(spec.get("require_fidelity_metrics", False)):
        has_fid = (kld_mean is not None) or (eff_ppl_delta is not None) or (logit_cos is not None)
        if not has_fid:
            errs.append(
                f"{prefix}: accepted run {run!r} requires at least one quant-fidelity metric "
                "(kld_mean, ppl_delta_pct or ppl_wikitext2+ppl_ref, or logit_cos)"
            )

    return errs


def _has_finite_num(metrics: Dict[str, Any], key: str) -> bool:
    val = metrics.get(key)
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _requires_watchdog_fields(entry: Dict[str, Any]) -> bool:
    ts = entry.get("ts")
    if not isinstance(ts, str) or len(ts) < 10:
        return True
    return ts[:10] >= WATCHDOG_REQUIRED_SINCE


def validate_entries(
    rows: List[Tuple[int, Dict[str, Any]]],
    tolerance: float = 0.0,
    require_fidelity: bool = False,
) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    errors: List[str] = []
    seen_keys: set = set()
    best_by_track: Dict[str, Dict[str, Any]] = {}
    counts_by_track: Dict[str, Dict[str, int]] = {}

    required_str = ("ts", "track", "model", "run", "commit", "status")

    for lineno, entry in rows:
        prefix = f"line {lineno}"
        for key in required_str:
            val = entry.get(key)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{prefix}: missing/empty string field '{key}'")

        status = entry.get("status")
        if status not in VALID_STATUSES:
            errors.append(f"{prefix}: invalid status {status!r}; expected one of {VALID_STATUSES}")

        gates_ok = entry.get("gates_ok")
        if not isinstance(gates_ok, bool):
            errors.append(f"{prefix}: 'gates_ok' must be boolean")

        score = entry.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            errors.append(f"{prefix}: 'score' must be a finite number")
            score_f = None
        else:
            score_f = float(score)
            if score_f < 0.0:
                errors.append(f"{prefix}: 'score' must be non-negative (got {score_f})")

        metrics = entry.get("metrics")
        if not isinstance(metrics, dict):
            errors.append(f"{prefix}: 'metrics' must be an object")
            metrics = {}

        track = entry.get("track") if isinstance(entry.get("track"), str) else ""
        run = entry.get("run") if isinstance(entry.get("run"), str) else ""
        if track and track not in TRACKS:
            errors.append(
                f"{prefix}: unknown track {track!r}; expected a registered track in TRACKS"
            )
        if track and run:
            key_pair = (track, run)
            if key_pair in seen_keys:
                errors.append(f"{prefix}: duplicate (track, run) = ({track!r}, {run!r})")
            seen_keys.add(key_pair)

        if track and score_f is not None and isinstance(metrics, dict):
            expected = compute_score(track, metrics)
            if expected is not None and abs(score_f - expected) > SCORE_EPSILON:
                errors.append(
                    f"{prefix}: score {score_f:.3f} != formula score {expected:.3f} for track {track!r}"
                )

        spec = TRACKS.get(track, {})
        if isinstance(metrics, dict):
            errors.extend(
                _validate_fidelity_metrics(prefix, run, status, spec, metrics, require_fidelity)
            )

        if status == "accepted":
            if gates_ok is not True:
                errors.append(f"{prefix}: accepted run {run!r} has gates_ok={gates_ok!r}")
            require_wd = _requires_watchdog_fields(entry)
            if require_wd:
                for req_num_key in (
                    "peak_vram_mib",
                    "peak_sys_ram_gib",
                    "optane_max_media_c",
                    "ddr4_dimm_max_c",
                ):
                    if not _has_finite_num(metrics, req_num_key):
                        errors.append(
                            f"{prefix}: accepted run {run!r} missing required watchdog metric '{req_num_key}'"
                        )
                if not isinstance(metrics.get("optane_all_ok"), bool):
                    errors.append(
                        f"{prefix}: accepted run {run!r} missing required watchdog boolean 'optane_all_ok'"
                    )
                if spec.get("zone_b_spill_max_gib") is not None and not _has_finite_num(metrics, "zone_b_spill_gib"):
                    errors.append(
                        f"{prefix}: accepted run {run!r} missing required capped metric 'zone_b_spill_gib'"
                    )
                if spec.get("optane_read_max_gb_s") is not None and not _has_finite_num(metrics, "optane_read_gb_s"):
                    errors.append(
                        f"{prefix}: accepted run {run!r} missing required capped metric 'optane_read_gb_s'"
                    )
                if bool(spec.get("require_engram", False)):
                    eng_val = metrics.get("engram_enabled")
                    if eng_val is None:
                        errors.append(
                            f"{prefix}: accepted run {run!r} missing required boolean 'engram_enabled' (must be true)"
                        )
                    elif not isinstance(eng_val, bool):
                        errors.append(
                            f"{prefix}: accepted run {run!r} has non-boolean 'engram_enabled'={eng_val!r} (must be true)"
                        )
            vram = metrics.get("peak_vram_mib")
            if isinstance(vram, (int, float)) and not isinstance(vram, bool) and float(vram) > VRAM_CAP_MIB:
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches VRAM cap ({vram} > {VRAM_CAP_MIB} MiB)"
                )
            ram = metrics.get("peak_sys_ram_gib")
            if isinstance(ram, (int, float)) and not isinstance(ram, bool) and float(ram) > SYS_RAM_CAP_GIB:
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches SysRAM cap ({ram} > {SYS_RAM_CAP_GIB} GiB)"
                )
            opt_c = metrics.get("optane_max_media_c")
            if isinstance(opt_c, (int, float)) and not isinstance(opt_c, bool) and float(opt_c) >= OPTANE_TEMP_CAP_C:
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches Optane temp cap ({opt_c} >= {OPTANE_TEMP_CAP_C} C)"
                )
            dimm_c = metrics.get("ddr4_dimm_max_c")
            if isinstance(dimm_c, (int, float)) and not isinstance(dimm_c, bool) and float(dimm_c) >= DDR4_DIMM_TEMP_CAP_C:
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches DDR4 DIMM temp cap ({dimm_c} >= {DDR4_DIMM_TEMP_CAP_C} C)"
                )
            if "optane_all_ok" in metrics and metrics["optane_all_ok"] is not True:
                errors.append(
                    f"{prefix}: accepted run {run!r} failed Optane DIMM health gate (optane_all_ok={metrics['optane_all_ok']!r})"
                )
            if bool(spec.get("require_engram", False)) and metrics.get("engram_enabled") is False:
                errors.append(
                    f"{prefix}: accepted run {run!r} disabled mandatory Engram/PLE/N-gram table (engram_enabled=false)"
                )
            zb_cap = spec.get("zone_b_spill_max_gib")
            zb_val = metrics.get("zone_b_spill_gib")
            if (
                zb_cap is not None
                and isinstance(zb_val, (int, float))
                and not isinstance(zb_val, bool)
                and float(zb_val) > float(zb_cap)
            ):
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches Zone-B spill cap ({zb_val} > {zb_cap} GiB)"
                )
            opt_bw_cap = spec.get("optane_read_max_gb_s")
            opt_bw_val = metrics.get("optane_read_gb_s")
            if (
                opt_bw_cap is not None
                and isinstance(opt_bw_val, (int, float))
                and not isinstance(opt_bw_val, bool)
                and float(opt_bw_val) > float(opt_bw_cap)
            ):
                errors.append(
                    f"{prefix}: accepted run {run!r} breaches sustained Optane thermal BW cap "
                    f"({opt_bw_val} > {opt_bw_cap} GB/s)"
                )

        if track:
            counts = counts_by_track.setdefault(track, {"baseline": 0, "accepted": 0, "rejected": 0})
            if status in counts:
                counts[status] += 1

        if track and status in ("baseline", "accepted") and score_f is not None:
            prev = best_by_track.get(track)
            if prev is not None:
                prev_score = float(prev["score"])
                if score_f + tolerance < prev_score:
                    errors.append(
                        f"{prefix}: monotonic regression on track {track!r}: "
                        f"{run!r} score {score_f:.3f} < previous frontier {prev['run']!r} ({prev_score:.3f})"
                    )
                else:
                    best_by_track[track] = entry
            else:
                best_by_track[track] = entry

    summary: Dict[str, Dict[str, Any]] = {}
    for track, best in best_by_track.items():
        spec = TRACKS.get(track, {})
        ceiling = spec.get("ceiling_score")
        pct = round(100.0 * float(best["score"]) / float(ceiling), 1) if ceiling else None
        summary[track] = {
            "best": best,
            "counts": counts_by_track.get(track, {}),
            "ceiling_score": ceiling,
            "ceiling_pct": pct,
        }
    return errors, summary


def ledger_row_to_metrics(row: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    metrics: Dict[str, Any] = {}
    mapping = (
        ("c1_decode", "c1_decode"),
        ("sustained_c1", "sustained_c1"),
        ("c4_aggregate", "c4_aggregate"),
        ("c8_aggregate", "c8_aggregate"),
        ("prefill_4096", "prefill_4096"),
        ("prefill_32000", "prefill_32000"),
        ("ttft_short_ms", "ttft_short_ms"),
        ("startup_s", "startup_s"),
        ("peak_vram_mib", "peak_vram_mib"),
        ("peak_sys_ram_gib", "peak_sys_ram_gib"),
    )
    for src, dst in mapping:
        val = row.get(src)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            metrics[dst] = round(float(val), 3)
    if "sustained_c1" not in metrics and isinstance(row.get("sustained_c1_decode"), (int, float)):
        metrics["sustained_c1"] = round(float(row["sustained_c1_decode"]), 3)
    if "prefill_32000" not in metrics and isinstance(row.get("prefill_32768"), (int, float)):
        metrics["prefill_32000"] = round(float(row["prefill_32768"]), 3)
    hw_end = row.get("hw_end")
    if isinstance(hw_end, dict):
        opt_c = hw_end.get("optane_max_media_c")
        if isinstance(opt_c, (int, float)) and not isinstance(opt_c, bool):
            metrics["optane_max_media_c"] = round(float(opt_c), 1)
        dimm_c = hw_end.get("ddr4_dimm_max_c")
        if isinstance(dimm_c, (int, float)) and not isinstance(dimm_c, bool):
            metrics["ddr4_dimm_max_c"] = round(float(dimm_c), 1)
        if isinstance(hw_end.get("optane_all_ok"), bool):
            metrics["optane_all_ok"] = hw_end["optane_all_ok"]
    srv_metrics = row.get("metrics")
    if isinstance(srv_metrics, dict):
        for k, digits in (
            ("vram_hit_pct", 2),
            ("spec_accept_rate_pct", 2),
            ("r4_hit_pct", 2),
            ("optane_read_gb_s", 3),
            ("zone_b_spill_gib", 3),
            ("gguf_evicted_gib", 3),
        ):
            v = srv_metrics.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                metrics[k] = round(float(v), digits)
    for k, digits in (
        ("r4_hit_pct", 2),
        ("optane_read_gb_s", 3),
        ("zone_b_spill_gib", 3),
        ("gguf_evicted_gib", 3),
    ):
        if k not in metrics:
            v = row.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                metrics[k] = round(float(v), digits)
    if isinstance(hw_end, dict) and isinstance(hw_end.get("numa"), dict):
        numa = hw_end["numa"]
        for k in ("zone_b_spill_gib", "gguf_evicted_gib"):
            if k not in metrics:
                v = numa.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    metrics[k] = round(float(v), 3)
    fidelity_src = row.get("fidelity") if isinstance(row.get("fidelity"), dict) else row
    for fk, digits in (
        ("kld_mean", 5),
        ("kld_p99", 5),
        ("ppl_wikitext2", 4),
        ("ppl_ref", 4),
        ("ppl_delta_pct", 3),
        ("logit_cos", 5),
        ("top1_agree_pct", 2),
        ("quality_index", 2),
        ("quant_bpw", 3),
    ):
        fv = fidelity_src.get(fk)
        if fv is None and fidelity_src is not row:
            fv = row.get(fk)
        if isinstance(fv, (int, float)) and not isinstance(fv, bool):
            metrics[fk] = round(float(fv), digits)
    qt = fidelity_src.get("quant_tier") or row.get("quant_tier")
    if isinstance(qt, str) and qt.strip():
        metrics["quant_tier"] = qt.strip()
    if isinstance(row.get("engram_enabled"), bool):
        metrics["engram_enabled"] = row["engram_enabled"]
    elif isinstance(srv_metrics, dict) and isinstance(srv_metrics.get("engram_enabled"), bool):
        metrics["engram_enabled"] = srv_metrics["engram_enabled"]
    gates_ok = bool(row.get("ok", False))
    return metrics, gates_ok


def record_entry(
    frontier_path: Path,
    track: str,
    run: str,
    commit: str,
    status: str,
    metrics: Dict[str, Any],
    gates_ok: bool,
    score: Optional[float] = None,
    model: Optional[str] = None,
    notes: str = "",
    source: str = "",
    ts: Optional[str] = None,
) -> Dict[str, Any]:
    if track not in TRACKS:
        raise ValueError(f"unknown track {track!r}; expected a registered track in TRACKS")
    if score is None:
        computed = compute_score(track, metrics)
        if computed is None:
            raise ValueError(f"cannot compute score for track {track!r}")
        score = computed
    if model is None:
        spec = TRACKS.get(track)
        model = spec["model"] if spec else "unknown"
    if ts is None:
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    entry: Dict[str, Any] = {
        "ts": ts,
        "track": track,
        "model": model,
        "run": run,
        "commit": commit,
        "status": status,
        "score": round(float(score), 3),
        "gates_ok": bool(gates_ok),
        "metrics": metrics,
    }
    if notes:
        entry["notes"] = notes
    if source:
        entry["source"] = source

    existing: List[Tuple[int, Dict[str, Any]]] = []
    if frontier_path.exists():
        existing = load_entries(frontier_path)
    next_lineno = (existing[-1][0] + 1) if existing else 1
    errors, _ = validate_entries(existing + [(next_lineno, entry)])
    if errors:
        raise ValueError("frontier validation failed:\n  " + "\n  ".join(errors))

    frontier_path.parent.mkdir(parents=True, exist_ok=True)
    with frontier_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, separators=(", ", ": "), sort_keys=False) + "\n")
    return entry


def _fmt(val: Any, suffix: str = "", digits: int = 2) -> str:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return "-"
    return f"{float(val):.{digits}f}{suffix}"


def render_markdown(rows: List[Tuple[int, Dict[str, Any]]]) -> str:
    _, summary = validate_entries(rows)
    by_track: Dict[str, List[Dict[str, Any]]] = {}
    for _, entry in rows:
        by_track.setdefault(entry["track"], []).append(entry)

    ordered_tracks: List[str] = [t for t in TRACKS if t in by_track]
    for t in sorted(by_track):
        if t not in ordered_tracks:
            ordered_tracks.append(t)

    lines: List[str] = [
        "# Tiberius-Infer Performance Frontier",
        "",
        "Generated from [`FRONTIER.jsonl`](FRONTIER.jsonl) via `./scripts/frontier.py render`.",
        "Monotonic non-regression is enforced by `./scripts/frontier.py check` across all `baseline` and `accepted` entries per track.",
        "",
        "## Reward Functions",
        "",
        "- **Hy4-Flash / Pure-VRAM & Zone-A MoE (`hy4` formula)**: `score = 0.45*c1 + 0.25*c4 + 0.15*c8 + 0.15*(0.5*(p4k/20) + 0.5*(p32k/20))`",
        "- **DeepSeek-V4.1-Flash / 3-Tier Optane MoE (`dsv41` formula)**: `score = 0.50*c1 + 0.30*c4 + 0.20*(0.5*(p4k/20) + 0.5*(p32k/20))`",
        "- **Intelligence x Speed**: `fidelity_factor = min(1, exp(-2*kld_mean) * max(0.5, 1 - max(0, ppl_delta_pct)/20))`, `eff_quality = quality_index * fidelity_factor`, `iq_c1 = (eff_quality / 100) * c1`.",
        f"- **Hard Watchdog Caps** (`accepted` runs): `peak_vram_mib <= {VRAM_CAP_MIB:.0f} MiB`, `peak_sys_ram_gib <= {SYS_RAM_CAP_GIB:.1f} GiB`, `optane_max_media_c < {OPTANE_TEMP_CAP_C:.0f} C`, `ddr4_dimm_max_c < {DDR4_DIMM_TEMP_CAP_C:.0f} C`, `gates_ok == true`, plus per-track KLD/PPL/cosine/Zone-B/Engram gates.",
        "",
        "## Current Frontier Summary",
        "",
        "| Track | Best Run | Commit | Score | % Ceiling | c=1 (tok/s) | c=4 agg | c=8 agg | 4K prefill | 32K prefill | VRAM (MiB) | SysRAM (GiB) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for track in ordered_tracks:
        info = summary.get(track)
        if not info:
            continue
        best = info["best"]
        m = best.get("metrics", {})
        pct = f"{info['ceiling_pct']:.1f}%" if info["ceiling_pct"] is not None else "-"
        lines.append(
            f"| `{track}` | `{best['run']}` | `{best['commit']}` | **{best['score']:.3f}** | {pct} | "
            f"{_fmt(m.get('c1_decode'))} | {_fmt(m.get('c4_aggregate'))} | {_fmt(m.get('c8_aggregate'))} | "
            f"{_fmt(m.get('prefill_4096'), digits=1)} | {_fmt(m.get('prefill_32000'), digits=1)} | "
            f"{_fmt(m.get('peak_vram_mib'), digits=0)} | {_fmt(m.get('peak_sys_ram_gib'))} |"
        )

    pareto_rows = compute_pareto(summary)
    has_fidelity = any(
        (r["kld_mean"] is not None)
        or (r["ppl_delta_pct"] is not None)
        or (r["quality_index"] is not None)
        for r in pareto_rows
    )
    if has_fidelity:
        lines.extend(
            [
                "",
                "## Quant-Fidelity & Intelligence x Speed Pareto",
                "",
                "| Track | Quant | c=1 | KLD | PPL Delta | Cos | Quality | Eff Quality | IQ x c=1 | Pareto |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for pr in pareto_rows:
            p_lbl = "FRONTIER" if pr["pareto_optimal"] is True else ("dominated" if pr["pareto_optimal"] is False else "-")
            lines.append(
                f"| `{pr['track']}` | `{pr['quant_tier']}` | {_fmt(pr['c1_decode'])} | "
                f"{_fmt(pr['kld_mean'], digits=4)} | {_fmt(pr['ppl_delta_pct'], '%', digits=2)} | "
                f"{_fmt(pr['logit_cos'], digits=4)} | {_fmt(pr['quality_index'], digits=1)} | "
                f"{_fmt(pr['eff_quality'], digits=1)} | {_fmt(pr['iq_c1'], digits=2)} | {p_lbl} |"
            )

    lines.extend(["", "## Track History", ""])
    for track in ordered_tracks:
        spec = TRACKS.get(track, {})
        label = spec.get("label", track)
        ceiling = spec.get("ceiling_score")
        ceil_desc = spec.get("ceiling_desc", "")
        lines.append(f"### `{track}` — {label}")
        if ceiling is not None:
            lines.append(f"Physical ceiling score: **{ceiling:.3f}** ({ceil_desc})")
        lines.append("")
        lines.append("| # | Date | Run | Commit | Status | Score | Delta | c=1 | c=4 | c=8 | 4K | 32K | Gates | Notes |")
        lines.append("| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
        prev_frontier: Optional[float] = None
        for idx, entry in enumerate(by_track[track], start=1):
            m = entry.get("metrics", {})
            st = entry["status"]
            sc = float(entry["score"])
            if prev_frontier is None:
                delta_str = "base"
            else:
                delta = sc - prev_frontier
                delta_str = f"{delta:+.3f}"
            if st in ("baseline", "accepted"):
                prev_frontier = sc
            date_s = entry["ts"][:10]
            gates_s = "PASS" if entry.get("gates_ok") else "FAIL"
            notes_s = str(entry.get("notes", "")).replace("|", "/")
            lines.append(
                f"| {idx} | {date_s} | `{entry['run']}` | `{entry['commit']}` | `{st}` | "
                f"{sc:.3f} | {delta_str} | {_fmt(m.get('c1_decode'))} | {_fmt(m.get('c4_aggregate'))} | "
                f"{_fmt(m.get('c8_aggregate'))} | {_fmt(m.get('prefill_4096'), digits=1)} | "
                f"{_fmt(m.get('prefill_32000'), digits=1)} | {gates_s} | {notes_s} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_ascii_curve(
    rows: List[Tuple[int, Dict[str, Any]]],
    track_filter: Optional[str] = None,
    width: int = 56,
    height: int = 10,
) -> str:
    by_track: Dict[str, List[Dict[str, Any]]] = {}
    for _, entry in rows:
        t = entry["track"]
        if track_filter and t != track_filter:
            continue
        by_track.setdefault(t, []).append(entry)

    if not by_track:
        return "(no matching frontier entries)\n"

    blocks: List[str] = []
    ordered_tracks = [t for t in TRACKS if t in by_track] + [t for t in sorted(by_track) if t not in TRACKS]
    for track in ordered_tracks:
        entries = by_track[track]
        spec = TRACKS.get(track, {})
        ceiling = spec.get("ceiling_score")
        scores = [float(e["score"]) for e in entries]
        hi = max(scores + ([float(ceiling)] if ceiling is not None else [1.0]))
        lo = min(0.0, min(scores))
        span = max(hi - lo, 1e-6)

        grid = [[" " for _ in range(width)] for _ in range(height)]

        if ceiling is not None:
            cy = height - 1 - int(round((float(ceiling) - lo) / span * (height - 1)))
            cy = max(0, min(height - 1, cy))
            for x in range(width):
                grid[cy][x] = "-"

        n = len(entries)
        pts: List[Tuple[int, int, str]] = []
        for idx, e in enumerate(entries):
            x = int(round(idx / max(n - 1, 1) * (width - 1))) if n > 1 else 0
            y = height - 1 - int(round((float(e["score"]) - lo) / span * (height - 1)))
            y = max(0, min(height - 1, y))
            ch = "x" if e["status"] == "rejected" else ("*" if e["status"] == "accepted" else "o")
            pts.append((x, y, ch))

        accepted_pts = [(x, y) for (x, y, ch) in pts if ch != "x"]
        for i in range(1, len(accepted_pts)):
            x0, y0 = accepted_pts[i - 1]
            x1, y1 = accepted_pts[i]
            steps = max(abs(x1 - x0), abs(y1 - y0), 1)
            for s in range(1, steps):
                xi = int(round(x0 + (x1 - x0) * s / steps))
                yi = int(round(y0 + (y1 - y0) * s / steps))
                if grid[yi][xi] in (" ", "-"):
                    grid[yi][xi] = "."

        for x, y, ch in pts:
            grid[y][x] = ch

        accepted = [e for e in entries if e["status"] != "rejected"]
        best = accepted[-1] if accepted else entries[-1]
        pct = f" ({100.0 * float(best['score']) / float(ceiling):.1f}% ceiling)" if ceiling else ""
        header = f"=== {track}: best={best['score']:.3f}{pct} [{best['run']}] ==="
        out = [header]
        for r in range(height):
            val = hi - (r / max(height - 1, 1)) * span
            out.append(f"{val:6.1f} |{''.join(grid[r])}|")
        out.append("       +" + "-" * width + "+")
        out.append(f"       runs 1..{n}   legend: o=baseline *=accepted x=rejected ---=ceiling")
        blocks.append("\n".join(out))
    return "\n\n".join(blocks) + "\n"


def _render_pareto_scatter_panel(
    pareto_rows: List[Dict[str, Any]],
    track_colors: Dict[str, str],
) -> str:
    scored = [p for p in pareto_rows if p["c1_decode"] > 0.0 and p["eff_quality"] is not None]
    if not scored:
        return (
            '<section class="panel pareto-panel">'
            '<div class="panel-head"><h2>2D Intelligence &times; Speed Pareto Frontier '
            '<code>c1_decode vs eff_quality</code></h2>'
            '<span class="pill" style="border-color:#64748b;color:#94a3b8">no scored tracks</span></div>'
            '<div class="card-metrics">Record tracks with c1_decode &gt; 0 to plot the Pareto frontier.</div>'
            "</section>"
        )

    svg_w, svg_h = 860, 320
    pad_l, pad_r, pad_t, pad_b = 64, 34, 24, 46
    plot_w = svg_w - pad_l - pad_r
    plot_h = svg_h - pad_t - pad_b

    max_c1 = max(float(p["c1_decode"]) for p in scored)
    max_x = max(10.0, max_c1 * 1.15)
    min_x = 0.0

    qs = [float(p["eff_quality"]) for p in scored]
    lo_q = min(qs)
    hi_q = max(qs)
    min_y = max(0.0, math.floor((lo_q - 6.0) / 5.0) * 5.0)
    max_y = min(100.0, math.ceil((hi_q + 6.0) / 5.0) * 5.0)
    if max_y - min_y < 12.0:
        mid_q = 0.5 * (lo_q + hi_q)
        min_y = max(0.0, mid_q - 8.0)
        max_y = min(100.0, mid_q + 8.0)

    def sx(v: float) -> float:
        return pad_l + ((v - min_x) / max(max_x - min_x, 1e-6)) * plot_w

    def sy(v: float) -> float:
        return pad_t + plot_h - ((v - min_y) / max(max_y - min_y, 1e-6)) * plot_h

    svg_parts: List[str] = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" class="chart-svg pareto-svg" role="img" '
        f'aria-label="2D Intelligence vs Speed Pareto scatter (c1_decode vs eff_quality)">',
    ]

    for tick in range(5):
        yv = min_y + (max_y - min_y) * tick / 4.0
        yp = sy(yv)
        svg_parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{svg_w - pad_r}" y2="{yp:.1f}" stroke="#1e293b" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:.0f}</text>'
        )
    for tick in range(6):
        xv = min_x + (max_x - min_x) * tick / 5.0
        xp = sx(xv)
        svg_parts.append(
            f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{pad_t + plot_h}" stroke="#1e293b" stroke-width="1"/>'
            f'<text x="{xp:.1f}" y="{pad_t + plot_h + 16}" text-anchor="middle" fill="#94a3b8" font-size="11">{xv:.0f}</text>'
        )

    svg_parts.append(
        f'<text x="{pad_l + plot_w * 0.5:.1f}" y="{svg_h - 8}" text-anchor="middle" fill="#94a3b8" font-size="11">'
        f'c=1 Decode Speed (tok/s) &rarr;</text>'
    )
    svg_parts.append(
        f'<text x="16" y="{pad_t + plot_h * 0.5:.1f}" text-anchor="middle" fill="#94a3b8" font-size="11" '
        f'transform="rotate(-90 16 {pad_t + plot_h * 0.5:.1f})">Effective Quality (eff_quality) &rarr;</text>'
    )

    # Subtle iso-IQxC1 reference curves (eff_quality * c1 / 100 = const)
    iq_vals = [float(p["iq_c1"]) for p in scored if p.get("iq_c1") is not None]
    if iq_vals:
        max_iq = max(iq_vals)
        for frac in (0.35, 0.65, 0.95):
            iso = max_iq * frac
            if iso <= 0.0:
                continue
            curve_pts: List[str] = []
            for step_i in range(1, 61):
                cx = min_x + (max_x - min_x) * (step_i / 60.0)
                if cx <= 1e-6:
                    continue
                cy = 100.0 * iso / cx
                if min_y <= cy <= max_y:
                    curve_pts.append(f"{sx(cx):.1f},{sy(cy):.1f}")
            if len(curve_pts) >= 2:
                svg_parts.append(
                    f'<polyline points="{" ".join(curve_pts)}" fill="none" stroke="#334155" '
                    f'stroke-width="1" stroke-dasharray="3 4" opacity="0.75"/>'
                )
                lx, ly = curve_pts[-1].split(",")
                svg_parts.append(
                    f'<text x="{float(lx) - 4:.1f}" y="{float(ly) - 4:.1f}" text-anchor="end" '
                    f'fill="#64748b" font-size="9">IQxC1={iso:.1f}</text>'
                )

    frontier_pts = sorted(
        [p for p in scored if p["pareto_optimal"] is True],
        key=lambda x: (float(x["c1_decode"]), -float(x["eff_quality"])),
    )
    if len(frontier_pts) >= 2:
        f_coords = [f"{sx(float(p['c1_decode'])):.1f},{sy(float(p['eff_quality'])):.1f}" for p in frontier_pts]
        first_x = f_coords[0].split(",")[0]
        last_x = f_coords[-1].split(",")[0]
        base_y = f"{pad_t + plot_h:.1f}"
        poly = " ".join([f"{first_x},{base_y}"] + f_coords + [f"{last_x},{base_y}"])
        svg_parts.append(f'<polygon points="{poly}" fill="#34d399" fill-opacity="0.07"/>')
        svg_parts.append(
            f'<polyline points="{" ".join(f_coords)}" fill="none" stroke="#34d399" '
            f'stroke-width="2.5" stroke-dasharray="6 3"/>'
        )

    placed_labels: List[Tuple[float, float]] = []
    ordered_pts = sorted(scored, key=lambda x: (float(x["c1_decode"]), float(x["eff_quality"])))
    for p in ordered_pts:
        track = p["track"]
        px = sx(float(p["c1_decode"]))
        py = sy(float(p["eff_quality"]))
        color = track_colors.get(track, "#38bdf8")
        is_front = p["pareto_optimal"] is True
        fid_tag = "measured" if p.get("fidelity_measured") else "ref-prior"
        p_status = "FRONTIER" if is_front else f"dominated by {', '.join(p.get('dominated_by') or [])}"
        tip = (
            f"{track} [{p_status}] | model={p['model']} quant={p['quant_tier']} | "
            f"c1={float(p['c1_decode']):.2f} tok/s | eff_quality={float(p['eff_quality']):.2f} "
            f"(Q={_fmt(p.get('quality_index'), digits=1)}, ff={_fmt(p.get('fidelity_factor'), digits=3)} {fid_tag}) | "
            f"IQxC1={_fmt(p.get('iq_c1'), digits=2)} | score={float(p['score']):.3f} | run={p['run']}"
        )
        if p.get("kld_mean") is not None:
            tip += f" | KLD={_fmt(p.get('kld_mean'), digits=4)}"
        if p.get("ppl_delta_pct") is not None:
            tip += f" | dPPL={_fmt(p.get('ppl_delta_pct'), '%', digits=2)}"

        anchor = "end" if px > svg_w - pad_r - 120 else "start"
        lx = px - 10.0 if anchor == "end" else px + 10.0
        ly = py - 8.0
        for ox, oy in placed_labels:
            if abs(lx - ox) < 96.0 and abs(ly - oy) < 15.0:
                ly = oy + 15.0
        ly = max(pad_t + 12.0, min(pad_t + plot_h - 6.0, ly))
        placed_labels.append((lx, ly))

        star = "" if p.get("fidelity_measured") else "*"
        label_txt = f"{track}{star}"
        p_kind = "frontier" if is_front else "dominated"
        if is_front:
            svg_parts.append(
                f'<g class="pt pareto-pt" data-pareto-track="{html.escape(track)}" data-pareto="{p_kind}" '
                f'data-tip="{html.escape(tip)}">'
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="10.5" fill="none" stroke="#34d399" stroke-opacity="0.45" stroke-width="2"/>'
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{color}" stroke="#ecfdf5" stroke-width="1.5"/>'
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" fill="#e2e8f0" font-size="11" font-weight="600">'
                f'{html.escape(label_txt)}</text>'
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="13" fill="transparent"/></g>'
            )
        else:
            svg_parts.append(
                f'<g class="pt pareto-pt" data-pareto-track="{html.escape(track)}" data-pareto="{p_kind}" '
                f'data-tip="{html.escape(tip)}">'
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="#0f172a" stroke="{color}" stroke-width="2" stroke-opacity="0.85"/>'
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" fill="#94a3b8" font-size="10">'
                f'{html.escape(label_txt)}</text>'
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="11" fill="transparent"/></g>'
            )

    svg_parts.append("</svg>")

    chips: List[str] = []
    for p in pareto_rows:
        if p["eff_quality"] is None or p["c1_decode"] <= 0.0:
            continue
        is_front = p["pareto_optimal"] is True
        cls = "pchip pchip-front" if is_front else "pchip pchip-dom"
        badge = "FRONTIER" if is_front else "dom"
        chips.append(
            f'<span class="{cls}" data-pareto-track="{html.escape(p["track"])}" data-pareto="{"frontier" if is_front else "dominated"}">'
            f'<b>{html.escape(p["track"])}</b> {html.escape(str(p["quant_tier"]))} '
            f'c1={float(p["c1_decode"]):.1f} effQ={float(p["eff_quality"]):.1f} '
            f'IQxC1={_fmt(p.get("iq_c1"), digits=2)} [{badge}]</span>'
        )

    n_front = len(frontier_pts)
    return (
        '<section class="panel pareto-panel">'
        '<div class="panel-head">'
        '<h2>2D Intelligence &times; Speed Pareto Frontier <code>c1_decode vs eff_quality</code></h2>'
        '<div class="pareto-controls">'
        '<button class="fbtn pmode active" data-pmode="all">All points</button>'
        '<button class="fbtn pmode" data-pmode="frontier">Frontier only</button>'
        f'<span class="pill" style="border-color:#34d399;color:#34d399">{n_front} frontier / {len(scored)} tracks</span>'
        "</div></div>"
        + "".join(svg_parts)
        + '<div class="pareto-legend">'
        '<span><i class="dot-front"></i> Pareto-optimal frontier</span>'
        '<span><i class="dot-dom"></i> Dominated track</span>'
        '<span>* = unmeasured ref-prior fidelity (run <code>eval_fidelity.py</code>)</span>'
        '<span>Click any point to filter track</span>'
        "</div>"
        f'<div class="pareto-chips">{"".join(chips)}</div>'
        "</section>"
    )


def render_html_viewer(rows: List[Tuple[int, Dict[str, Any]]], track_filter: Optional[str] = None) -> str:
    filtered_rows = [(idx, e) for idx, e in rows if not track_filter or e["track"] == track_filter]
    entries = [e for _, e in filtered_rows]
    by_track: Dict[str, List[Dict[str, Any]]] = {}
    for e in entries:
        by_track.setdefault(e["track"], []).append(e)

    ordered_tracks = [t for t in TRACKS if t in by_track] + [t for t in sorted(by_track) if t not in TRACKS]

    palette = ["#38bdf8", "#34d399", "#fbbf24", "#c084fc", "#f97316", "#f472b6", "#2dd4bf"]
    track_colors = {t: palette[i % len(palette)] for i, t in enumerate(ordered_tracks)}
    _, summary = validate_entries(filtered_rows)
    pareto_rows = compute_pareto(summary)
    pareto_html = _render_pareto_scatter_panel(pareto_rows, track_colors)

    cards_html: List[str] = []
    charts_html: List[str] = []

    for tidx, track in enumerate(ordered_tracks):
        t_entries = by_track[track]
        spec = TRACKS.get(track, {})
        label = spec.get("label", track)
        ceiling = spec.get("ceiling_score")
        color = track_colors[track]
        accepted = [e for e in t_entries if e["status"] != "rejected"]
        best = accepted[-1] if accepted else t_entries[-1]
        bm = best.get("metrics", {})
        pct = f"{100.0 * float(best['score']) / float(ceiling):.1f}%" if ceiling else "n/a"

        iq = compute_iq_speed(track, float(best["score"]), bm)
        fid_bits: List[str] = []
        if bm.get("kld_mean") is not None:
            fid_bits.append(f"KLD={_fmt(bm.get('kld_mean'), digits=4)}")
        ppl_d = effective_ppl_delta_pct(bm)
        if ppl_d is not None:
            fid_bits.append(f"dPPL={_fmt(ppl_d, '%', digits=2)}")
        if iq["iq_c1"] is not None:
            fid_bits.append(f"IQxC1={iq['iq_c1']:.2f}")
        fid_html = (
            f'<div class="card-metrics">{" | ".join(fid_bits)}</div>'
            if fid_bits
            else ""
        )

        cards_html.append(
            f'<div class="card" data-track="{html.escape(track)}">'
            f'<div class="card-track" style="color:{color}">{html.escape(track)}</div>'
            f'<div class="card-score">{float(best["score"]):.3f} <span class="card-pct">{pct}</span></div>'
            f'<div class="card-meta">{html.escape(best["run"])} @ {html.escape(best["commit"])}</div>'
            f'<div class="card-metrics">c1={_fmt(bm.get("c1_decode"))} | c4={_fmt(bm.get("c4_aggregate"))} | '
            f'4K={_fmt(bm.get("prefill_4096"), digits=0)} | 32K={_fmt(bm.get("prefill_32000"), digits=0)}</div>'
            f'{fid_html}'
            f'</div>'
        )

        svg_w, svg_h = 640, 240
        pad_l, pad_r, pad_t, pad_b = 54, 24, 20, 34
        plot_w = svg_w - pad_l - pad_r
        plot_h = svg_h - pad_t - pad_b
        max_y = max([float(e["score"]) for e in t_entries] + ([float(ceiling)] if ceiling else [1.0])) * 1.06
        min_y = 0.0
        n = len(t_entries)

        def sx(i: int) -> float:
            if n <= 1:
                return pad_l + plot_w * 0.5
            return pad_l + (i / (n - 1)) * plot_w

        def sy(val: float) -> float:
            return pad_t + plot_h - ((val - min_y) / max(max_y - min_y, 1e-6)) * plot_h

        svg_parts: List[str] = [
            f'<svg viewBox="0 0 {svg_w} {svg_h}" class="chart-svg" role="img" aria-label="{html.escape(track)} frontier curve">',
        ]
        for tick in range(5):
            yv = min_y + (max_y - min_y) * tick / 4.0
            yp = sy(yv)
            svg_parts.append(
                f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{svg_w - pad_r}" y2="{yp:.1f}" stroke="#1e293b" stroke-width="1"/>'
                f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{yv:.1f}</text>'
            )

        if ceiling is not None:
            cy = sy(float(ceiling))
            svg_parts.append(
                f'<line x1="{pad_l}" y1="{cy:.1f}" x2="{svg_w - pad_r}" y2="{cy:.1f}" '
                f'stroke="#f87171" stroke-width="1.5" stroke-dasharray="6 4"/>'
                f'<text x="{svg_w - pad_r}" y="{cy - 5:.1f}" text-anchor="end" fill="#f87171" font-size="11">'
                f'Ceiling {float(ceiling):.2f}</text>'
            )

        acc_coords: List[str] = []
        area_coords: List[str] = []
        for idx, e in enumerate(t_entries):
            if e["status"] != "rejected":
                px, py = sx(idx), sy(float(e["score"]))
                acc_coords.append(f"{px:.1f},{py:.1f}")
                area_coords.append(f"{px:.1f},{py:.1f}")

        if len(acc_coords) >= 2:
            first_x = acc_coords[0].split(",")[0]
            last_x = acc_coords[-1].split(",")[0]
            base_y = f"{pad_t + plot_h:.1f}"
            poly = " ".join([f"{first_x},{base_y}"] + area_coords + [f"{last_x},{base_y}"])
            svg_parts.append(f'<polygon points="{poly}" fill="{color}" fill-opacity="0.12"/>')
            svg_parts.append(
                f'<polyline points="{" ".join(acc_coords)}" fill="none" stroke="{color}" stroke-width="2.5"/>'
            )

        for idx, e in enumerate(t_entries):
            px, py = sx(idx), sy(float(e["score"]))
            m = e.get("metrics", {})
            tip = (
                f"{e['run']} ({e['status']}, {e['commit']}) | score={float(e['score']):.3f} | "
                f"c1={_fmt(m.get('c1_decode'))} c4={_fmt(m.get('c4_aggregate'))} c8={_fmt(m.get('c8_aggregate'))} "
                f"4K={_fmt(m.get('prefill_4096'), digits=1)} 32K={_fmt(m.get('prefill_32000'), digits=1)}"
            )
            if m.get("kld_mean") is not None:
                tip += f" | kld={_fmt(m.get('kld_mean'), digits=4)}"
            ppl_d_pt = effective_ppl_delta_pct(m)
            if ppl_d_pt is not None:
                tip += f" | dPPL={_fmt(ppl_d_pt, '%', digits=2)}"
            if m.get("quality_index") is not None:
                tip += f" | Q={_fmt(m.get('quality_index'), digits=1)}"
            if e.get("notes"):
                tip += f" | {e['notes']}"
            if e["status"] == "rejected":
                svg_parts.append(
                    f'<g class="pt" data-tip="{html.escape(tip)}">'
                    f'<line x1="{px - 4:.1f}" y1="{py - 4:.1f}" x2="{px + 4:.1f}" y2="{py + 4:.1f}" stroke="#ef4444" stroke-width="2"/>'
                    f'<line x1="{px - 4:.1f}" y1="{py + 4:.1f}" x2="{px + 4:.1f}" y2="{py - 4:.1f}" stroke="#ef4444" stroke-width="2"/>'
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8" fill="transparent"/></g>'
                )
            else:
                fill = "#0f172a" if e["status"] == "baseline" else color
                svg_parts.append(
                    f'<g class="pt" data-tip="{html.escape(tip)}">'
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{fill}" stroke="{color}" stroke-width="2"/>'
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="transparent"/></g>'
                )
            if idx in (0, n - 1) or n <= 6:
                lbl = e["run"][:14]
                svg_parts.append(
                    f'<text x="{px:.1f}" y="{svg_h - 10}" text-anchor="middle" fill="#94a3b8" font-size="10">'
                    f'{html.escape(lbl)}</text>'
                )

        svg_parts.append("</svg>")
        charts_html.append(
            f'<section class="panel" data-track="{html.escape(track)}">'
            f'<div class="panel-head"><h2>{html.escape(label)} <code>{html.escape(track)}</code></h2>'
            f'<span class="pill" style="border-color:{color};color:{color}">best {float(best["score"]):.3f} ({pct})</span></div>'
            + "".join(svg_parts)
            + "</section>"
        )

    table_rows: List[str] = []
    for e in entries:
        m = e.get("metrics", {})
        st = e["status"]
        table_rows.append(
            f'<tr data-track="{html.escape(e["track"])}" class="st-{html.escape(st)}">'
            f'<td><code>{html.escape(e["track"])}</code></td>'
            f'<td>{html.escape(e["ts"][:10])}</td>'
            f'<td><code>{html.escape(e["run"])}</code></td>'
            f'<td><code>{html.escape(e["commit"])}</code></td>'
            f'<td><span class="badge badge-{html.escape(st)}">{html.escape(st)}</span></td>'
            f'<td class="num"><b>{float(e["score"]):.3f}</b></td>'
            f'<td class="num">{_fmt(m.get("c1_decode"))}</td>'
            f'<td class="num">{_fmt(m.get("c4_aggregate"))}</td>'
            f'<td class="num">{_fmt(m.get("c8_aggregate"))}</td>'
            f'<td class="num">{_fmt(m.get("prefill_4096"), digits=1)}</td>'
            f'<td class="num">{_fmt(m.get("prefill_32000"), digits=1)}</td>'
            f'<td class="num">{_fmt(m.get("peak_vram_mib"), digits=0)}</td>'
            f'<td>{html.escape(str(e.get("notes", "")))}</td></tr>'
        )

    filter_btns = ['<button class="fbtn active" data-filter="all">All tracks</button>'] + [
        f'<button class="fbtn" data-filter="{html.escape(t)}">{html.escape(t)}</button>'
        for t in ordered_tracks
    ]

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>tiberius-infer Frontier Viewer</title>
<style>
:root {{ --bg:#0b1120; --panel:#111827; --border:#1f2937; --text:#e2e8f0; --muted:#94a3b8; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; padding:24px; background:var(--bg); color:var(--text); font:14px/1.5 ui-sans-serif,system-ui,-apple-system,sans-serif; }}
header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:18px; }}
h1 {{ margin:0; font-size:20px; letter-spacing:-0.01em; }}
.filters {{ display:flex; flex-wrap:wrap; gap:8px; }}
.fbtn {{ background:var(--panel); color:var(--text); border:1px solid var(--border); padding:6px 12px; border-radius:999px; cursor:pointer; font-size:12px; }}
.fbtn.active {{ background:#1e293b; border-color:#38bdf8; color:#38bdf8; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin-bottom:20px; }}
.card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }}
.card-track {{ font-size:12px; font-weight:600; font-family:ui-monospace,monospace; }}
.card-score {{ font-size:24px; font-weight:700; margin:4px 0; }}
.card-pct {{ font-size:12px; color:var(--muted); font-weight:500; }}
.card-meta,.card-metrics {{ font-size:12px; color:var(--muted); font-family:ui-monospace,monospace; }}
.charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:16px; margin-bottom:24px; }}
.panel {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }}
.panel-head {{ display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px; }}
.panel h2 {{ margin:0; font-size:15px; }}
.panel code {{ color:var(--muted); font-size:12px; }}
.pill {{ border:1px solid; border-radius:999px; padding:2px 9px; font-size:12px; font-family:ui-monospace,monospace; }}
.chart-svg {{ width:100%; height:auto; display:block; }}
.pt {{ cursor:pointer; }}
#tip {{ position:fixed; pointer-events:none; background:#020617; color:#f8fafc; border:1px solid #334155; padding:8px 10px; border-radius:6px; font:12px ui-monospace,monospace; max-width:460px; display:none; z-index:99; }}
table {{ width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--border); border-radius:10px; overflow:hidden; font-size:12px; }}
th,td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; }}
th {{ background:#0f172a; color:var(--muted); font-weight:600; }}
td.num,th.num {{ text-align:right; font-family:ui-monospace,monospace; }}
.badge {{ padding:2px 7px; border-radius:999px; font-size:11px; font-family:ui-monospace,monospace; }}
.badge-baseline {{ background:#1e293b; color:#cbd5e1; }}
.badge-accepted {{ background:#064e3b; color:#6ee7b7; }}
.badge-rejected {{ background:#450a0a; color:#fca5a5; }}
.pareto-panel {{ margin-bottom:20px; }}
.pareto-controls {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; }}
.pareto-legend {{ display:flex; flex-wrap:wrap; gap:14px; font-size:11px; color:var(--muted); margin-top:8px; align-items:center; }}
.dot-front,.dot-dom {{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:4px; vertical-align:middle; }}
.dot-front {{ background:#34d399; box-shadow:0 0 0 3px rgba(52,211,153,0.3); }}
.dot-dom {{ background:#0f172a; border:2px solid #94a3b8; }}
.pareto-chips {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }}
.pchip {{ font:11px ui-monospace,monospace; padding:3px 8px; border-radius:6px; border:1px solid var(--border); cursor:pointer; }}
.pchip-front {{ background:#052e26; border-color:#10b981; color:#a7f3d0; }}
.pchip-dom {{ background:#0f172a; color:var(--muted); }}
.dimmed {{ opacity:0.22; }}
.hidden {{ display:none !important; }}
</style>
</head>
<body>
<header>
  <div><h1>tiberius-infer Frontier, Pareto &amp; Loss-Curve Viewer</h1></div>
  <div class="filters">{"".join(filter_btns)}</div>
</header>
<div class="cards">{"".join(cards_html)}</div>
{pareto_html}
<div class="charts">{"".join(charts_html)}</div>
<table>
  <thead><tr><th>Track</th><th>Date</th><th>Run</th><th>Commit</th><th>Status</th><th class="num">Score</th><th class="num">c=1</th><th class="num">c=4</th><th class="num">c=8</th><th class="num">4K</th><th class="num">32K</th><th class="num">VRAM</th><th>Notes</th></tr></thead>
  <tbody>{"".join(table_rows)}</tbody>
</table>
<div id="tip"></div>
<script>
const tip = document.getElementById('tip');
let activeTrack = 'all';
let paretoMode = 'all';
function applyFilters() {{
  document.querySelectorAll('.fbtn[data-filter]').forEach(b => {{
    b.classList.toggle('active', b.dataset.filter === activeTrack);
  }});
  document.querySelectorAll('[data-track]').forEach(el => {{
    el.classList.toggle('hidden', activeTrack !== 'all' && el.dataset.track !== activeTrack);
  }});
  document.querySelectorAll('[data-pareto-track]').forEach(el => {{
    const hideDom = paretoMode === 'frontier' && el.dataset.pareto !== 'frontier';
    el.classList.toggle('hidden', hideDom);
    el.classList.toggle('dimmed', activeTrack !== 'all' && el.dataset.paretoTrack !== activeTrack);
  }});
}}
document.querySelectorAll('.pt').forEach(el => {{
  el.addEventListener('mouseenter', () => {{ tip.textContent = el.dataset.tip; tip.style.display = 'block'; }});
  el.addEventListener('mousemove', e => {{ tip.style.left = Math.min(window.innerWidth - 480, e.clientX + 12) + 'px'; tip.style.top = (e.clientY + 12) + 'px'; }});
  el.addEventListener('mouseleave', () => {{ tip.style.display = 'none'; }});
}});
document.querySelectorAll('.pareto-pt, .pchip').forEach(el => {{
  el.addEventListener('click', () => {{
    const t = el.dataset.paretoTrack;
    activeTrack = (activeTrack === t) ? 'all' : t;
    applyFilters();
  }});
}});
document.querySelectorAll('.fbtn[data-filter]').forEach(btn => {{
  btn.addEventListener('click', () => {{
    activeTrack = btn.dataset.filter;
    applyFilters();
  }});
}});
document.querySelectorAll('.pmode').forEach(btn => {{
  btn.addEventListener('click', () => {{
    paretoMode = btn.dataset.pmode;
    document.querySelectorAll('.pmode').forEach(b => b.classList.toggle('active', b === btn));
    applyFilters();
  }});
}});
</script>
</body>
</html>
"""


_BACKTICK_RE = re.compile(r"`([^`]+)`")

INBOX_CATEGORIES: Tuple[Tuple[str, str], ...] = (
    ("open_rung", "Open Rung"),
    ("missing_baseline", "Missing Baseline"),
    ("missing_fidelity", "Missing Fidelity"),
    ("stage3_onboarding", "Stage-3 Onboarding"),
    ("rejected_dead_end", "Rejected Dead End"),
)
_CATEGORY_LABEL = dict(INBOX_CATEGORIES)
_CATEGORY_ORDER = {k: i for i, (k, _) in enumerate(INBOX_CATEGORIES)}


def _split_md_row(line: str) -> List[str]:
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return []
    return [cell.strip() for cell in stripped[1:-1].split("|")]


def _is_md_sep(cells: List[str]) -> bool:
    return bool(cells) and all(bool(re.fullmatch(r":?-{2,}:?", c.replace(" ", ""))) for c in cells)


def parse_goal_markdown(goal_path: Optional[Path]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"open_rungs": [], "tracks": {}}
    if goal_path is None or not goal_path.is_file():
        return out
    lines = goal_path.read_text(encoding="utf-8").splitlines()
    table_kind: Optional[str] = None
    for raw in lines:
        line = raw.strip()
        if not line.startswith("|"):
            table_kind = None
            continue
        cells = _split_md_row(line)
        if not cells or _is_md_sep(cells):
            continue
        c0 = cells[0].lower()
        if c0 == "rung" and len(cells) >= 4:
            table_kind = "rung"
            continue
        if c0.startswith("track") and len(cells) >= 5:
            table_kind = "tracks"
            continue
        if table_kind == "rung" and len(cells) >= 4:
            rung_id = cells[0].strip("` ")
            targets = _BACKTICK_RE.findall(cells[1])
            objective = cells[2]
            status_raw = cells[3]
            st_up = status_raw.upper()
            if ("OPEN" in st_up or "PARTIAL" in st_up) and not st_up.lstrip("* ").startswith("DONE"):
                out["open_rungs"].append(
                    {
                        "rung": rung_id,
                        "targets": targets,
                        "targets_raw": cells[1],
                        "objective": objective,
                        "status": status_raw,
                    }
                )
        elif table_kind == "tracks" and len(cells) >= 5:
            track_names = _BACKTICK_RE.findall(cells[0])
            crate_tokens = _BACKTICK_RE.findall(cells[1])
            crate_s = crate_tokens[0] if crate_tokens else cells[1].strip("` ")
            for tname in track_names:
                out["tracks"][tname] = {
                    "crate": crate_s,
                    "memory_tier": cells[2],
                    "quant_caps": cells[3],
                    "status": cells[4],
                }
    return out


def _suggest_track_command(track: str, spec: Dict[str, Any], kind: str) -> str:
    crate = spec.get("crate", "")
    model = spec.get("model", track)
    if kind == "missing_fidelity":
        return (
            f"./scripts/eval_fidelity.py --ref-logits <ref.json> --cand-logits <cand.json> "
            f"--gate-track {track} --export-frontier FRONTIER.jsonl --commit <sha>"
        )
    if kind == "stage3_onboarding":
        return (
            f"./scripts/verify.sh --gpu --model {model} && "
            f"./scripts/eval_fidelity.py --ref-logits <ref.json> --cand-logits <cand.json> --gate-track {track}"
        )
    if crate == "ti-qwen4":
        cfg = "configs/qfn-iq3s-dflash2.json" if track.startswith("qfn-") else "configs/qwen4-35b-iq3s.json"
        return (
            f"./scripts/bench_qwen4.py run --config {cfg} "
            f"--ledger /tmp/tiberius_qwen4_ledger.jsonl --frontier FRONTIER.jsonl --track {track} --commit <sha>"
        )
    if crate == "ti-dsv41":
        cfg_map = {
            "dsv41-http-hybrid-ms4": "configs/best-dsv41-hybrid-ms4.json",
            "dsv41-http-hybrid": "configs/best-dsv41-hybrid.json",
            "dsv41-iq3s-off": "configs/dsv41-iq3s-off.json",
            "dsv41-1214-ud-iq3xxs-off": "configs/dsv41-1214-ud-iq3xxs-off.json",
            "dsv41-1214-ud-iq3xxs-hybrid": "configs/dsv41-1214-ud-iq3xxs-hybrid.json",
            "dsv41-1214-iq2xxs-off": "configs/dsv41-1214-iq2xxs-off.json",
            "dsv41-1214-iq2xxs-hybrid": "configs/dsv41-1214-iq2xxs-hybrid.json",
            "dsv41-1214-iq2xxs-hybrid-ms4": "configs/dsv41-1214-iq2xxs-hybrid-ms4.json",
            "dsv41-mxfp4-off": "configs/dsv41-mxfp4-off.json",
        }
        cfg = cfg_map.get(track, "configs/best-dsv41-off-ms4.json")
        return (
            f"./scripts/bench_dsv41.py run --config {cfg} "
            f"--ledger /tmp/tiberius_dsv41_ledger.jsonl --frontier FRONTIER.jsonl --track {track} --commit <sha>"
        )
    if crate == "ti-hy4":
        cfg = "configs/best-sq96-off.json" if "sq96" in track else "configs/best-sq128-off.json"
        return (
            f"./scripts/bench_hy4.py run --config {cfg} "
            f"--ledger /tmp/tiberius_hy4_ledger.jsonl --frontier FRONTIER.jsonl --track {track} --commit <sha>"
        )
    return f"./scripts/frontier.py record --track {track} --run <run> --commit <sha> --status baseline --render"


def build_decision_inbox(
    rows: List[Tuple[int, Dict[str, Any]]],
    goal_path: Optional[Path] = DEFAULT_GOAL,
) -> List[Dict[str, Any]]:
    _, summary = validate_entries(rows)
    goal_info = parse_goal_markdown(goal_path)
    goal_tracks: Dict[str, Dict[str, Any]] = goal_info["tracks"]
    items: List[Dict[str, Any]] = []

    # 1. Open / partial rungs from GOAL.md
    for rung in goal_info["open_rungs"]:
        rid = rung["rung"]
        targets = rung["targets"]
        crates = sorted({TRACKS[t]["crate"] for t in targets if t in TRACKS})
        ev_parts: List[str] = [f"GOAL.md status: {rung['status']}"]
        for t in targets:
            if t in summary:
                b = summary[t]["best"]
                m = b.get("metrics", {})
                ev_parts.append(f"{t}: best={float(b['score']):.3f} (c1={_fmt(m.get('c1_decode'))}, run={b['run']})")
            elif t in TRACKS:
                ev_parts.append(f"{t}: no FRONTIER.jsonl baseline yet")
        primary_t = targets[0] if targets else ""
        next_cmd = (
            _suggest_track_command(primary_t, TRACKS[primary_t], "open_rung")
            if primary_t in TRACKS
            else "./scripts/frontier.py check && ./scripts/frontier.py curve"
        )
        items.append(
            {
                "id": f"rung:{rid}",
                "priority": "P0",
                "priority_rank": 0,
                "category": "open_rung",
                "category_label": _CATEGORY_LABEL["open_rung"],
                "title": f"Close Rung {rid} ({', '.join(targets) if targets else rung['targets_raw']})",
                "tracks": targets,
                "crate": ", ".join(crates) if crates else "-",
                "status": "OPEN / PARTIAL",
                "summary": rung["objective"],
                "evidence": " | ".join(ev_parts),
                "next_action": next_cmd,
                "source": "GOAL.md",
            }
        )

    # 2. Registered tracks lacking an accepted/baseline FRONTIER.jsonl entry
    for track, spec in TRACKS.items():
        if track in summary:
            continue
        ginfo = goal_tracks.get(track, {})
        g_status = str(ginfo.get("status", ""))
        g_up = g_status.upper()
        if "STAGE 3" in g_up or "STAGE 0" in g_up:
            cat = "stage3_onboarding"
            prio, prank = "P2", 2
            title = f"Complete Stage-3 live bring-up for {track}"
            summary_txt = f"Stage 0-2 offline verified ({spec.get('crate')}, {spec.get('quant_tier')}); live tiberius parity, fidelity, and baseline pending."
        elif "DEPLOYED PROD" in g_up or "PRIORITY #1" in g_up or "LIVE-QUALIFIED" in g_up:
            cat = "missing_baseline"
            named_in_status = set(_BACKTICK_RE.findall(g_status))
            if ("DEPLOYED PROD" in g_up or "LIVE-QUALIFIED" in g_up) and (named_in_status & set(TRACKS)) and track not in named_in_status:
                prio, prank = "P1", 1
                summary_txt = f"Registered sibling track ({spec.get('label', track)}) lacks an accepted or baseline FRONTIER.jsonl entry."
            else:
                prio, prank = "P0", 0
                summary_txt = f"High-priority active track ({spec.get('label', track)}) has zero entries in FRONTIER.jsonl."
            title = f"Record FRONTIER.jsonl baseline for {track}"
        else:
            cat = "missing_baseline"
            prio, prank = "P1", 1
            title = f"Record FRONTIER.jsonl baseline for {track}"
            summary_txt = f"Registered track ({spec.get('label', track)}) lacks an accepted or baseline FRONTIER.jsonl entry."

        caps: List[str] = [f"tier={spec.get('memory_tier', '-')}", f"quant={spec.get('quant_tier', '-')}"]
        if spec.get("kld_max") is not None:
            caps.append(f"kld<={spec['kld_max']}")
        if spec.get("ppl_delta_max_pct") is not None:
            caps.append(f"dPPL<={spec['ppl_delta_max_pct']}%")
        if spec.get("optane_read_max_gb_s") is not None:
            caps.append(f"optane<={spec['optane_read_max_gb_s']} GB/s")
        ev = f"GOAL.md: {g_status}" if g_status else str(spec.get("ceiling_desc", ""))
        ev_full = f"{ev} | Caps: {', '.join(caps)}" if ev else f"Caps: {', '.join(caps)}"

        items.append(
            {
                "id": f"{cat}:{track}",
                "priority": prio,
                "priority_rank": prank,
                "category": cat,
                "category_label": _CATEGORY_LABEL[cat],
                "title": title,
                "tracks": [track],
                "crate": str(spec.get("crate", "-")),
                "status": "STAGE-3 PENDING" if cat == "stage3_onboarding" else "BASELINE PENDING",
                "summary": summary_txt,
                "evidence": ev_full,
                "next_action": _suggest_track_command(track, spec, cat),
                "source": "TRACKS+GOAL.md" if ginfo else "TRACKS",
            }
        )

    # 3. Active frontier tracks missing measured quant fidelity (kld_mean / ppl_delta_pct)
    for track, info in summary.items():
        best = info["best"]
        m = best.get("metrics", {})
        spec = TRACKS.get(track, {})
        has_kld_or_ppl = (_opt_float(m, "kld_mean") is not None) or (effective_ppl_delta_pct(m) is not None)
        if has_kld_or_ppl:
            continue
        req_fid = bool(spec.get("require_fidelity_metrics", False))
        prio, prank = ("P0", 0) if req_fid else ("P1", 1)
        items.append(
            {
                "id": f"fidelity:{track}",
                "priority": prio,
                "priority_rank": prank,
                "category": "missing_fidelity",
                "category_label": _CATEGORY_LABEL["missing_fidelity"],
                "title": f"Measure quant fidelity (KLD/PPL) for {track}",
                "tracks": [track],
                "crate": str(spec.get("crate", "-")),
                "status": "UNMEASURED FIDELITY",
                "summary": (
                    f"Best run {best['run']} (score={float(best['score']):.3f}, c1={_fmt(m.get('c1_decode'))}) "
                    f"lacks measured kld_mean/ppl_delta_pct; Pareto currently uses unverified ref_quality_index={_fmt(spec.get('ref_quality_index'), digits=1)}."
                ),
                "evidence": f"run={best['run']} @ {best['commit']} | quant={spec.get('quant_tier', '-')} | cos_min={_fmt(spec.get('logit_cos_min'), digits=2)}",
                "next_action": _suggest_track_command(track, spec, "missing_fidelity"),
                "source": "FRONTIER.jsonl",
            }
        )

    # 4. Recent rejected dead ends (negative-result memory)
    rejected_rows = [e for _, e in rows if e.get("status") == "rejected"]
    for rej in reversed(rejected_rows[-20:]):
        rtrack = str(rej.get("track", ""))
        rrun = str(rej.get("run", ""))
        spec = TRACKS.get(rtrack, {})
        m = rej.get("metrics", {})
        notes_s = str(rej.get("notes") or "No rejection notes recorded.")
        items.append(
            {
                "id": f"rejected:{rtrack}:{rrun}",
                "priority": "P3",
                "priority_rank": 3,
                "category": "rejected_dead_end",
                "category_label": _CATEGORY_LABEL["rejected_dead_end"],
                "title": f"Review rejected trial {rrun} ({rtrack})",
                "tracks": [rtrack] if rtrack else [],
                "crate": str(spec.get("crate", "-")),
                "status": "REJECTED",
                "summary": notes_s,
                "evidence": (
                    f"ts={str(rej.get('ts', ''))[:10]} | commit={rej.get('commit', '-')} | "
                    f"score={float(rej.get('score', 0.0)):.3f} | gates_ok={rej.get('gates_ok')} | "
                    f"c1={_fmt(m.get('c1_decode'))} c4={_fmt(m.get('c4_aggregate'))}"
                ),
                "next_action": f"./scripts/frontier.py curve --track {rtrack}" if rtrack else "./scripts/frontier.py check",
                "source": "FRONTIER.jsonl",
            }
        )

    items.sort(key=lambda it: (it["priority_rank"], _CATEGORY_ORDER.get(it["category"], 99), it["id"]))
    return items


def select_next_decision(
    items: List[Dict[str, Any]],
    category_filter: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    filtered = [it for it in items if not category_filter or it["category"] == category_filter]
    if not filtered:
        return None
    if not category_filter:
        actionable = [it for it in filtered if it["category"] != "rejected_dead_end"]
        if actionable:
            return actionable[0]
    return filtered[0]


def render_inbox_next_cli(item: Optional[Dict[str, Any]]) -> str:
    if item is None:
        return "NEXT DECISION: Inbox zero — no matching actionable decisions.\n"
    trks = ", ".join(item["tracks"]) if item["tracks"] else "-"
    lines = [
        f"NEXT DECISION [{item['priority']}] [{item['category_label']}] {item['title']}",
        f"  id={item['id']} | tracks={trks} | crate={item['crate']} | status={item['status']} | src={item['source']}",
        f"  why:  {item['summary']}",
        f"  data: {item['evidence']}",
        f"  cmd:  {item['next_action']}",
    ]
    return "\n".join(lines) + "\n"


def render_inbox_cli(items: List[Dict[str, Any]], category_filter: Optional[str] = None) -> str:
    filtered = [it for it in items if not category_filter or it["category"] == category_filter]
    counts = {k: 0 for k, _ in INBOX_CATEGORIES}
    for it in filtered:
        if it["category"] in counts:
            counts[it["category"]] += 1

    lines: List[str] = [
        f"TIBERIUS-INFER DECISION INBOX ({len(filtered)} decisions)",
        "  "
        + " | ".join(f"{lbl}: {counts[key]}" for key, lbl in INBOX_CATEGORIES),
        "",
    ]
    if not filtered:
        lines.append("  Inbox zero — no matching decisions.")
        return "\n".join(lines) + "\n"

    for idx, it in enumerate(filtered, start=1):
        trks = ", ".join(it["tracks"]) if it["tracks"] else "-"
        lines.append(f"[{idx:02d}] [{it['priority']}] [{it['category_label']}] {it['title']}")
        lines.append(f"     tracks={trks} | crate={it['crate']} | status={it['status']} | src={it['source']}")
        lines.append(f"     why:  {it['summary']}")
        lines.append(f"     data: {it['evidence']}")
        lines.append(f"     next: {it['next_action']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_inbox_html(
    items: List[Dict[str, Any]],
    goal_path: Optional[Path] = None,
    frontier_path: Optional[Path] = None,
) -> str:
    payload_json = json.dumps(items, separators=(",", ":")).replace("</", "<\\/")
    cat_buttons = ['<button class="fbtn active" data-cat="all">All <span class="cnt" data-cnt="all"></span></button>'] + [
        f'<button class="fbtn" data-cat="{html.escape(k)}">{html.escape(lbl)} '
        f'<span class="cnt" data-cnt="{html.escape(k)}"></span></button>'
        for k, lbl in INBOX_CATEGORIES
    ]
    subtitle = f"{frontier_path.name if frontier_path else 'FRONTIER.jsonl'} + {goal_path.name if goal_path else 'GOAL.md'}"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>tiberius-infer Decision Inbox</title>
<style>
:root {{ --bg:#0b1120; --panel:#111827; --panel2:#0f172a; --border:#1f2937; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --green:#34d399; --amber:#fbbf24; --red:#f87171; --violet:#c084fc; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; padding:24px 20px 80px; background:var(--bg); color:var(--text); font:14px/1.55 ui-sans-serif,system-ui,-apple-system,sans-serif; }}
.wrap {{ max-width:860px; margin:0 auto; }}
header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:12px; margin-bottom:16px; }}
h1 {{ margin:0; font-size:20px; letter-spacing:-0.01em; }}
.sub {{ font-size:12px; color:var(--muted); font-family:ui-monospace,monospace; }}
.toolbar {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:14px; }}
.filters {{ display:flex; flex-wrap:wrap; gap:6px; }}
.fbtn {{ background:var(--panel); color:var(--text); border:1px solid var(--border); padding:5px 10px; border-radius:999px; cursor:pointer; font-size:12px; }}
.fbtn.active {{ background:#1e293b; border-color:var(--accent); color:var(--accent); }}
.cnt {{ opacity:0.75; font-family:ui-monospace,monospace; margin-left:3px; }}
.rail {{ display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:12px; font:12px ui-monospace,monospace; color:var(--muted); }}
.bar {{ flex:1; height:6px; background:#1e293b; border-radius:999px; overflow:hidden; }}
.bar-fill {{ height:100%; background:linear-gradient(90deg,#38bdf8,#34d399); width:0%; transition:width 0.15s ease; }}
.stage {{ background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:22px 24px; box-shadow:0 12px 32px rgba(0,0,0,0.35); }}
.meta-row {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-bottom:12px; }}
.prio {{ font:700 11px ui-monospace,monospace; padding:3px 8px; border-radius:6px; }}
.prio-P0 {{ background:#450a0a; color:#fca5a5; border:1px solid #dc2626; }}
.prio-P1 {{ background:#082f49; color:#7dd3fc; border:1px solid #0284c7; }}
.prio-P2 {{ background:#2e1065; color:#d8b4fe; border:1px solid #7c3aed; }}
.prio-P3 {{ background:#1e293b; color:#cbd5e1; border:1px solid #475569; }}
.cat-pill {{ font:600 11px ui-monospace,monospace; padding:3px 9px; border-radius:999px; background:#0f172a; border:1px solid var(--border); color:#cbd5e1; }}
.def-pill {{ font:600 11px ui-monospace,monospace; padding:3px 9px; border-radius:999px; background:#064e3b; color:#6ee7b7; }}
.title {{ margin:0 0 10px; font-size:21px; line-height:1.3; }}
.chips {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:14px; }}
.chip {{ font:12px ui-monospace,monospace; background:#0f172a; border:1px solid #1e293b; color:#93c5fd; padding:2px 8px; border-radius:6px; }}
.chip-crate {{ color:#fcd34d; }}
.summary {{ margin:0 0 14px; font-size:15px; color:#f1f5f9; }}
.box {{ background:var(--panel2); border:1px solid var(--border); border-radius:10px; padding:12px 14px; margin-bottom:12px; }}
.box-lbl {{ font:600 11px ui-monospace,monospace; color:var(--muted); text-transform:uppercase; letter-spacing:0.06em; margin-bottom:5px; }}
.ev-txt {{ font:12.5px/1.5 ui-monospace,monospace; color:#cbd5e1; word-break:break-word; }}
.cmd-row {{ display:flex; align-items:center; justify-content:space-between; gap:10px; }}
.cmd-code {{ font:12.5px/1.45 ui-monospace,monospace; color:#6ee7b7; word-break:break-all; }}
.actions {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-top:18px; padding-top:14px; border-top:1px solid var(--border); }}
.btn {{ background:#1e293b; color:#f8fafc; border:1px solid #334155; padding:8px 14px; border-radius:8px; cursor:pointer; font-size:13px; font-weight:600; }}
.btn:hover {{ border-color:var(--accent); }}
.btn-primary {{ background:#065f46; border-color:#10b981; color:#ecfdf5; }}
.btn-small {{ padding:4px 9px; font-size:11px; }}
.empty {{ text-align:center; padding:42px 20px; }}
.empty h2 {{ margin:0 0 8px; color:var(--green); }}
details.queue {{ margin-top:16px; background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:10px 14px; }}
details.queue summary {{ cursor:pointer; font:600 12px ui-monospace,monospace; color:var(--muted); }}
.qlist {{ list-style:none; margin:10px 0 0; padding:0; max-height:240px; overflow:auto; }}
.qitem {{ display:flex; align-items:center; gap:8px; padding:6px 8px; border-radius:6px; cursor:pointer; font-size:12px; border:1px solid transparent; }}
.qitem:hover {{ background:#0f172a; }}
.qitem.cur {{ background:#0f172a; border-color:var(--accent); }}
.qitem.is-def {{ opacity:0.5; text-decoration:line-through; }}
.kbd-bar {{ position:fixed; left:0; right:0; bottom:0; background:#020617; border-top:1px solid var(--border); padding:9px 16px; display:flex; flex-wrap:wrap; justify-content:center; gap:14px; font:11.5px ui-monospace,monospace; color:var(--muted); }}
kbd {{ background:#1e293b; color:#f8fafc; border:1px solid #334155; border-radius:4px; padding:1px 5px; font-size:11px; }}
#toast {{ position:fixed; top:16px; right:16px; background:#064e3b; color:#ecfdf5; border:1px solid #10b981; padding:8px 12px; border-radius:8px; font:12px ui-monospace,monospace; display:none; z-index:99; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>tiberius-infer Decision Inbox</h1>
      <div class="sub">Paradigm &sect;6 single-decision triage &middot; {html.escape(subtitle)}</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <button class="fbtn" id="toggleDef">Show deferred: OFF</button>
      <button class="fbtn" id="resetDef">Reset deferred</button>
    </div>
  </header>
  <div class="toolbar">
    <div class="filters">{"".join(cat_buttons)}</div>
  </div>
  <div class="rail">
    <span id="railText">Loading...</span>
    <div class="bar"><div class="bar-fill" id="barFill"></div></div>
  </div>
  <main class="stage" id="stage"></main>
  <details class="queue">
    <summary id="qSummary">Queue overview</summary>
    <ul class="qlist" id="qList"></ul>
  </details>
</div>
<div id="toast"></div>
<div class="kbd-bar">
  <span><kbd>j</kbd>/<kbd>&darr;</kbd> next</span>
  <span><kbd>k</kbd>/<kbd>&uarr;</kbd> prev</span>
  <span><kbd>d</kbd> defer / mark reviewed</span>
  <span><kbd>u</kbd> undo defer</span>
  <span><kbd>c</kbd> copy command</span>
  <span><kbd>0</kbd>-<kbd>5</kbd> category filter</span>
  <span><kbd>s</kbd> show deferred</span>
</div>
<script>
const ITEMS = {payload_json};
const CATS = ['all', 'open_rung', 'missing_baseline', 'missing_fidelity', 'stage3_onboarding', 'rejected_dead_end'];
const STORE_KEY = 'ti_decision_inbox_deferred_v1';
let deferred = new Set();
try {{
  const saved = JSON.parse(localStorage.getItem(STORE_KEY) || '[]');
  if (Array.isArray(saved)) deferred = new Set(saved);
}} catch (_e) {{}}
let undoStack = [];
let activeCat = 'all';
let showDeferred = false;
let curIdx = 0;

function saveDeferred() {{
  try {{ localStorage.setItem(STORE_KEY, JSON.stringify(Array.from(deferred))); }} catch (_e) {{}}
}}
function toast(msg) {{
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.display = 'block';
  clearTimeout(toast._t);
  toast._t = setTimeout(() => {{ el.style.display = 'none'; }}, 1800);
}}
function esc(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}}
function visibleItems() {{
  return ITEMS.filter(it => {{
    if (activeCat !== 'all' && it.category !== activeCat) return false;
    if (!showDeferred && deferred.has(it.id)) return false;
    return true;
  }});
}}
function updateCounts() {{
  CATS.forEach(c => {{
    const n = ITEMS.filter(it => (c === 'all' || it.category === c) && (showDeferred || !deferred.has(it.id))).length;
    const el = document.querySelector(`[data-cnt="${{c}}"]`);
    if (el) el.textContent = `(${{n}})`;
  }});
  document.getElementById('toggleDef').textContent = `Show deferred: ${{showDeferred ? 'ON' : 'OFF'}}`;
  document.querySelectorAll('.fbtn[data-cat]').forEach(b => b.classList.toggle('active', b.dataset.cat === activeCat));
}}
function render() {{
  updateCounts();
  const vis = visibleItems();
  if (curIdx >= vis.length) curIdx = Math.max(0, vis.length - 1);
  const doneCount = ITEMS.filter(it => deferred.has(it.id)).length;
  const pct = ITEMS.length ? Math.round((doneCount / ITEMS.length) * 100) : 100;
  document.getElementById('barFill').style.width = pct + '%';
  document.getElementById('railText').textContent = vis.length
    ? `Decision ${{curIdx + 1}} of ${{vis.length}} | ${{doneCount}}/${{ITEMS.length}} reviewed`
    : `0 remaining in view | ${{doneCount}}/${{ITEMS.length}} reviewed`;
  document.getElementById('qSummary').textContent = `Queue overview (${{vis.length}} in view, ${{doneCount}} deferred)`;

  const stage = document.getElementById('stage');
  if (!vis.length) {{
    stage.innerHTML = `<div class="empty"><h2>Inbox Zero</h2><p style="color:var(--muted)">All decisions in this view are deferred or resolved.</p><button class="btn" id="btnShowDef">Show deferred items</button></div>`;
    const b = document.getElementById('btnShowDef');
    if (b) b.addEventListener('click', () => {{ showDeferred = true; curIdx = 0; render(); }});
  }} else {{
    const it = vis[curIdx];
    const isDef = deferred.has(it.id);
    const trackChips = (it.tracks || []).map(t => `<span class="chip">${{esc(t)}}</span>`).join('');
    stage.innerHTML = `
      <div class="meta-row">
        <span class="prio prio-${{esc(it.priority)}}">${{esc(it.priority)}}</span>
        <span class="cat-pill">${{esc(it.category_label)}}</span>
        <span class="cat-pill">${{esc(it.status)}}</span>
        <span class="cat-pill">src: ${{esc(it.source)}}</span>
        ${{isDef ? '<span class="def-pill">REVIEWED / DEFERRED</span>' : ''}}
      </div>
      <h2 class="title">${{esc(it.title)}}</h2>
      <div class="chips">${{trackChips}}<span class="chip chip-crate">crate: ${{esc(it.crate)}}</span></div>
      <p class="summary">${{esc(it.summary)}}</p>
      <div class="box"><div class="box-lbl">Evidence &amp; Constraints</div><div class="ev-txt">${{esc(it.evidence)}}</div></div>
      <div class="box"><div class="box-lbl">Actionable Next Command</div><div class="cmd-row"><code class="cmd-code">${{esc(it.next_action)}}</code><button class="btn btn-small" id="btnCopy">Copy [c]</button></div></div>
      <div class="actions">
        <div style="display:flex;gap:8px;">
          <button class="btn" id="btnPrev">&larr; Prev [k]</button>
          <button class="btn" id="btnNext">Next [j] &rarr;</button>
        </div>
        <div style="display:flex;gap:8px;">
          <button class="btn" id="btnUndo">Undo [u]</button>
          <button class="btn btn-primary" id="btnDefer">${{isDef ? 'Restore [d]' : 'Defer / Reviewed [d]'}}</button>
        </div>
      </div>`;
    document.getElementById('btnPrev').addEventListener('click', () => step(-1));
    document.getElementById('btnNext').addEventListener('click', () => step(1));
    document.getElementById('btnDefer').addEventListener('click', toggleDeferCurrent);
    document.getElementById('btnUndo').addEventListener('click', undoDefer);
    document.getElementById('btnCopy').addEventListener('click', copyCurrentCmd);
  }}

  const ql = document.getElementById('qList');
  ql.innerHTML = vis.map((it, i) => `
    <li class="qitem ${{i === curIdx ? 'cur' : ''}} ${{deferred.has(it.id) ? 'is-def' : ''}}" data-i="${{i}}">
      <span class="prio prio-${{esc(it.priority)}}">${{esc(it.priority)}}</span>
      <span style="color:var(--muted);font-family:ui-monospace,monospace;">${{esc(it.category_label)}}</span>
      <span>${{esc(it.title)}}</span>
    </li>`).join('');
  ql.querySelectorAll('.qitem').forEach(li => {{
    li.addEventListener('click', () => {{ curIdx = Number(li.dataset.i); render(); }});
  }});
}}
function step(delta) {{
  const vis = visibleItems();
  if (!vis.length) return;
  curIdx = (curIdx + delta + vis.length) % vis.length;
  render();
}}
function toggleDeferCurrent() {{
  const vis = visibleItems();
  if (!vis.length) return;
  const it = vis[curIdx];
  const wasDef = deferred.has(it.id);
  if (wasDef) {{ deferred.delete(it.id); toast('Restored: ' + it.id); }}
  else {{ deferred.add(it.id); toast('Deferred/reviewed: ' + it.id); }}
  undoStack.push({{ id: it.id, prev: wasDef }});
  saveDeferred();
  render();
}}
function undoDefer() {{
  const last = undoStack.pop();
  if (!last) {{ toast('Nothing to undo'); return; }}
  if (last.prev) deferred.add(last.id); else deferred.delete(last.id);
  saveDeferred();
  toast('Undid: ' + last.id);
  render();
}}
function copyCurrentCmd() {{
  const vis = visibleItems();
  if (!vis.length) return;
  const txt = vis[curIdx].next_action;
  if (navigator.clipboard && navigator.clipboard.writeText) {{
    navigator.clipboard.writeText(txt).then(() => toast('Copied command')).catch(() => toast('Copy unavailable'));
  }} else {{
    toast(txt);
  }}
}}
document.querySelectorAll('.fbtn[data-cat]').forEach(btn => {{
  btn.addEventListener('click', () => {{ activeCat = btn.dataset.cat; curIdx = 0; render(); }});
}});
document.getElementById('toggleDef').addEventListener('click', () => {{ showDeferred = !showDeferred; curIdx = 0; render(); }});
document.getElementById('resetDef').addEventListener('click', () => {{ deferred.clear(); undoStack = []; saveDeferred(); curIdx = 0; toast('Cleared deferred state'); render(); }});
document.addEventListener('keydown', e => {{
  if (e.target && ['INPUT','TEXTAREA'].includes(e.target.tagName)) return;
  if (e.key === 'j' || e.key === 'ArrowDown' || e.key === 'ArrowRight') {{ e.preventDefault(); step(1); }}
  else if (e.key === 'k' || e.key === 'ArrowUp' || e.key === 'ArrowLeft') {{ e.preventDefault(); step(-1); }}
  else if (e.key === 'd') {{ e.preventDefault(); toggleDeferCurrent(); }}
  else if (e.key === 'u') {{ e.preventDefault(); undoDefer(); }}
  else if (e.key === 'c') {{ e.preventDefault(); copyCurrentCmd(); }}
  else if (e.key === 's') {{ e.preventDefault(); showDeferred = !showDeferred; curIdx = 0; render(); }}
  else if (e.key >= '0' && e.key <= '5') {{ activeCat = CATS[Number(e.key)]; curIdx = 0; render(); }}
}});
render();
</script>
</body>
</html>
"""


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="ti_frontier_test_") as td:
        tmp = Path(td)
        fp = tmp / "FRONTIER.jsonl"
        md = tmp / "FRONTIER.md"
        html_out = tmp / "frontier.html"
        ledger_p = tmp / "ledger.jsonl"

        s_hy4 = compute_score("hy4-sq128-off", {"c1_decode": 14.41, "c4_aggregate": 21.08, "c8_aggregate": 25.04, "prefill_4096": 518.9, "prefill_32000": 451.3})
        assert s_hy4 == 19.149, f"unexpected hy4 score: {s_hy4}"
        s_dsv = compute_score("dsv41-iq2xxs", {"c1_decode": 29.94, "c4_aggregate": 36.62, "prefill_4096": 494.4, "prefill_32000": 459.6})
        assert s_dsv == 30.726, f"unexpected dsv41 score: {s_dsv}"
        s_http_off = compute_score("dsv41-http-off", {"c1_decode": 17.61, "c4_aggregate": 22.83, "prefill_4096": 702.7, "prefill_32000": 839.8})
        assert s_http_off == 23.367, f"unexpected dsv41-http-off score: {s_http_off}"
        s_http_hyb = compute_score("dsv41-http-hybrid", {"c1_decode": 20.14, "prefill_4096": 790.0, "prefill_32000": 834.9})
        assert s_http_hyb == 18.195, f"unexpected dsv41-http-hybrid score: {s_http_hyb}"
        s_qfn = compute_score("qfn-iq3s-dflash2", {"c1_decode": 40.0, "c4_aggregate": 60.0, "prefill_4096": 1000.0, "prefill_32000": 800.0})
        assert s_qfn == 47.0, f"unexpected qfn-iq3s-dflash2 score: {s_qfn}"
        for tname, tspec in TRACKS.items():
            rq = tspec.get("ref_quality_index")
            assert isinstance(rq, (int, float)) and 0.0 < float(rq) <= 100.0, (tname, rq)
        for qfn_t in ("qfn-q6k", "qfn-iq4xs", "qfn-iq3s", "qfn-iq3s-dflash2"):
            assert TRACKS[qfn_t]["formula"] == "dsv41", (qfn_t, TRACKS[qfn_t]["formula"])

        ff_high_kld, ff_m = compute_fidelity_factor({"kld_mean": 0.5})
        assert ff_m is True and ff_high_kld < 0.5 and abs(ff_high_kld - round(math.exp(-1.0), 4)) < 1e-4, ff_high_kld

        base_wd = {
            "peak_vram_mib": 21100.0,
            "peak_sys_ram_gib": 100.0,
            "optane_max_media_c": 70.0,
            "ddr4_dimm_max_c": 68.0,
            "optane_all_ok": True,
            "engram_enabled": True,
        }
        record_entry(
            fp,
            track="hy4-sq128-off",
            run="base-1",
            commit="aaaa111",
            status="baseline",
            metrics={"c1_decode": 10.0, "c4_aggregate": 12.0, "c8_aggregate": 15.0, "prefill_4096": 200.0, "prefill_32000": 180.0, "peak_vram_mib": 19000.0},
            gates_ok=True,
            notes="baseline",
        )
        # Legacy pre-2026-12-10 accepted row without full thermal fields remains valid
        record_entry(
            fp,
            track="hy4-sq128-off",
            run="legacy-acc-1",
            commit="aaaa222",
            status="accepted",
            metrics={"c1_decode": 12.0, "c4_aggregate": 16.0, "c8_aggregate": 20.0, "prefill_4096": 300.0, "prefill_32000": 260.0, "peak_vram_mib": 20500.0},
            gates_ok=True,
            ts="2026-12-07T00:00:00Z",
            notes="legacy pre-cutoff accepted row",
        )
        record_entry(
            fp,
            track="hy4-sq128-off",
            run="acc-2",
            commit="bbbb222",
            status="accepted",
            metrics={"c1_decode": 14.0, "c4_aggregate": 20.0, "c8_aggregate": 24.0, "prefill_4096": 500.0, "prefill_32000": 440.0, "peak_vram_mib": 21100.0, "peak_sys_ram_gib": 135.0, "optane_max_media_c": 71.0, "ddr4_dimm_max_c": 69.0, "optane_all_ok": True, "engram_enabled": True},
            gates_ok=True,
            notes="improved",
        )
        record_entry(
            fp,
            track="hy4-sq128-off",
            run="rej-3",
            commit="cccc333",
            status="rejected",
            metrics={"c1_decode": 11.0, "c4_aggregate": 15.0, "c8_aggregate": 18.0, "prefill_4096": 400.0, "prefill_32000": 350.0},
            gates_ok=False,
            notes="regressed trial",
        )

        # Missing required watchdog fields on new (>= 2026-12-10) accepted rows MUST fail
        for missing_key in ("peak_vram_mib", "peak_sys_ram_gib", "optane_max_media_c", "ddr4_dimm_max_c", "optane_all_ok", "engram_enabled"):
            m_miss = {"c1_decode": 16.0, "c4_aggregate": 22.0, "c8_aggregate": 26.0, "prefill_4096": 520.0, "prefill_32000": 460.0, **base_wd}
            del m_miss[missing_key]
            try:
                record_entry(
                    fp,
                    track="hy4-sq128-off",
                    run=f"bad-miss-{missing_key}",
                    commit="dddd333",
                    status="accepted",
                    metrics=m_miss,
                    gates_ok=True,
                )
                raise AssertionError(f"expected missing watchdog failure for {missing_key}")
            except ValueError as exc:
                assert missing_key in str(exc), str(exc)

        # Missing zone_b_spill_gib or optane_read_gb_s on capped track MUST fail
        try:
            record_entry(
                fp,
                track="dsv41-iq3s-off",
                run="bad-miss-zone-b",
                commit="dddd334",
                status="accepted",
                metrics={"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, "kld_mean": 0.02, "optane_read_gb_s": 5.0, **base_wd},
                gates_ok=True,
            )
            raise AssertionError("expected missing zone_b_spill_gib failure")
        except ValueError as exc:
            assert "zone_b_spill_gib" in str(exc), str(exc)

        try:
            record_entry(
                fp,
                track="dsv41-iq3s-off",
                run="bad-miss-optane-bw",
                commit="dddd335",
                status="accepted",
                metrics={"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, "kld_mean": 0.02, "zone_b_spill_gib": 0.0, **base_wd},
                gates_ok=True,
            )
            raise AssertionError("expected missing optane_read_gb_s failure")
        except ValueError as exc:
            assert "optane_read_gb_s" in str(exc), str(exc)

        # Unknown / typo'd track names MUST fail explicitly in both validate_entries and record_entry
        unk_errs, _ = validate_entries(
            [
                (
                    1,
                    {
                        "ts": "2026-12-11T00:00:00Z",
                        "track": "hy4-sq128-typo",
                        "model": "hy4-flash",
                        "run": "typo-1",
                        "commit": "abc1234",
                        "status": "accepted",
                        "score": 25.0,
                        "gates_ok": True,
                        "metrics": {"c1_decode": 20.0, **base_wd},
                    },
                )
            ]
        )
        assert any("unknown track" in e for e in unk_errs), unk_errs
        try:
            record_entry(
                fp,
                track="nonexistent-track",
                run="typo-rec",
                commit="abc1234",
                status="baseline",
                score=10.0,
                metrics={"c1_decode": 10.0},
                gates_ok=True,
            )
            raise AssertionError("expected unknown track failure in record_entry")
        except ValueError as exc:
            assert "unknown track" in str(exc), str(exc)

        # Non-boolean engram_enabled on require_engram track (>= 2026-12-10) MUST fail
        try:
            record_entry(
                fp,
                track="hy4-sq128-off",
                run="bad-engram-str",
                commit="dddd336",
                status="accepted",
                metrics={"c1_decode": 16.0, "c4_aggregate": 22.0, "c8_aggregate": 26.0, "prefill_4096": 520.0, "prefill_32000": 460.0, **base_wd, "engram_enabled": "yes"},
                gates_ok=True,
            )
            raise AssertionError("expected non-boolean engram_enabled failure")
        except ValueError as exc:
            assert "engram_enabled" in str(exc), str(exc)

        # Regression on accepted MUST be rejected
        try:
            record_entry(
                fp,
                track="hy4-sq128-off",
                run="bad-reg",
                commit="dddd444",
                status="accepted",
                metrics={"c1_decode": 12.0, "c4_aggregate": 15.0, "c8_aggregate": 18.0, "prefill_4096": 400.0, "prefill_32000": 350.0, **base_wd},
                gates_ok=True,
            )
            raise AssertionError("expected regression failure")
        except ValueError as exc:
            assert "monotonic regression" in str(exc), str(exc)

        # VRAM cap breach on accepted MUST be rejected
        try:
            record_entry(
                fp,
                track="hy4-sq128-off",
                run="bad-vram",
                commit="eeee555",
                status="accepted",
                metrics={"c1_decode": 16.0, "c4_aggregate": 22.0, "c8_aggregate": 26.0, "prefill_4096": 520.0, "prefill_32000": 460.0, **base_wd, "peak_vram_mib": 21600.0},
                gates_ok=True,
            )
            raise AssertionError("expected VRAM cap failure")
        except ValueError as exc:
            assert "VRAM cap" in str(exc), str(exc)

        # gates_ok=False on accepted MUST be rejected
        try:
            record_entry(
                fp,
                track="hy4-sq128-off",
                run="bad-gate",
                commit="ffff666",
                status="accepted",
                metrics={"c1_decode": 16.0, "c4_aggregate": 22.0, "c8_aggregate": 26.0, "prefill_4096": 520.0, "prefill_32000": 460.0, **base_wd},
                gates_ok=False,
            )
            raise AssertionError("expected gates_ok failure")
        except ValueError as exc:
            assert "gates_ok" in str(exc), str(exc)

        # Score tampering MUST be caught
        try:
            record_entry(
                fp,
                track="hy4-sq128-off",
                run="bad-score",
                commit="1111777",
                status="accepted",
                score=99.0,
                metrics={"c1_decode": 15.0, "c4_aggregate": 21.0, "c8_aggregate": 25.0, "prefill_4096": 520.0, "prefill_32000": 460.0, **base_wd},
                gates_ok=True,
            )
            raise AssertionError("expected score mismatch failure")
        except ValueError as exc:
            assert "formula score" in str(exc), str(exc)

        # DDR4 DIMM temp cap, Optane health, mandatory Engram, Zone-B spill, and quant-fidelity gates
        for bad_name, bad_track, bad_metrics, needle in (
            (
                "bad-dimm",
                "hy4-sq128-off",
                {"c1_decode": 16.0, "c4_aggregate": 22.0, "c8_aggregate": 26.0, "prefill_4096": 520.0, "prefill_32000": 460.0, **base_wd, "ddr4_dimm_max_c": 80.0},
                "DDR4 DIMM temp cap",
            ),
            (
                "bad-optane-health",
                "hy4-sq128-off",
                {"c1_decode": 16.0, "c4_aggregate": 22.0, "c8_aggregate": 26.0, "prefill_4096": 520.0, "prefill_32000": 460.0, **base_wd, "optane_all_ok": False},
                "Optane DIMM health",
            ),
            (
                "bad-no-engram",
                "dsv41-http-off",
                {"c1_decode": 28.0, "c4_aggregate": 35.0, "prefill_4096": 800.0, "prefill_32000": 840.0, **base_wd, "engram_enabled": False},
                "Engram/PLE/N-gram",
            ),
            (
                "bad-missing-fid",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, **base_wd, "zone_b_spill_gib": 0.0, "optane_read_gb_s": 5.0},
                "quant-fidelity metric",
            ),
            (
                "bad-kld",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, **base_wd, "zone_b_spill_gib": 0.0, "optane_read_gb_s": 5.0, "kld_mean": 0.09},
                "KLD cap",
            ),
            (
                "bad-ppl",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, **base_wd, "zone_b_spill_gib": 0.0, "optane_read_gb_s": 5.0, "ppl_wikitext2": 5.5, "ppl_ref": 5.0},
                "PPL delta cap",
            ),
            (
                "bad-ppl-tamper",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, **base_wd, "zone_b_spill_gib": 0.0, "optane_read_gb_s": 5.0, "ppl_wikitext2": 5.5, "ppl_ref": 5.0, "ppl_delta_pct": 0.5},
                "ppl_delta_pct",
            ),
            (
                "bad-cos",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, **base_wd, "zone_b_spill_gib": 0.0, "optane_read_gb_s": 5.0, "logit_cos": 0.91},
                "logit cosine floor",
            ),
            (
                "bad-top1",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, **base_wd, "zone_b_spill_gib": 0.0, "optane_read_gb_s": 5.0, "kld_mean": 0.02, "top1_agree_pct": 65.0},
                "top-1 agreement floor",
            ),
            (
                "bad-zone-b",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, **base_wd, "kld_mean": 0.02, "zone_b_spill_gib": 1.2, "optane_read_gb_s": 5.0},
                "Zone-B spill cap",
            ),
            (
                "bad-optane-bw",
                "glm53-iq2xxs",
                {"c1_decode": 9.0, "c4_aggregate": 16.0, "prefill_4096": 400.0, "prefill_32000": 350.0, **base_wd, "zone_b_spill_gib": 0.0, "kld_mean": 0.08, "optane_read_gb_s": 14.2},
                "Optane thermal BW cap",
            ),
            (
                "bad-dsv41-optane-bw",
                "dsv41-iq3s-off",
                {"c1_decode": 22.0, "c4_aggregate": 30.0, "prefill_4096": 780.0, "prefill_32000": 820.0, **base_wd, "zone_b_spill_gib": 0.0, "kld_mean": 0.02, "optane_read_gb_s": 12.5},
                "Optane thermal BW cap",
            ),
        ):
            try:
                record_entry(
                    fp,
                    track=bad_track,
                    run=bad_name,
                    commit="dead999",
                    status="accepted",
                    metrics=bad_metrics,
                    gates_ok=True,
                )
                raise AssertionError(f"expected failure for {bad_name}")
            except ValueError as exc:
                assert needle in str(exc), f"{bad_name}: expected {needle!r} in {exc}"

        # Multi-model fidelity-gated accepted entries + 2D Pareto dominance check
        record_entry(
            fp,
            track="dsv41-iq3s-off",
            run="iq3s-dax-1",
            commit="aabb001",
            status="accepted",
            metrics={
                "c1_decode": 23.0,
                "c4_aggregate": 31.0,
                "prefill_4096": 790.0,
                "prefill_32000": 830.0,
                "peak_vram_mib": 20800.0,
                "peak_sys_ram_gib": 122.0,
                "optane_max_media_c": 71.0,
                "ddr4_dimm_max_c": 69.0,
                "optane_all_ok": True,
                "engram_enabled": True,
                "zone_b_spill_gib": 0.0,
                "optane_read_gb_s": 6.5,
                "kld_mean": 0.018,
                "ppl_wikitext2": 5.06,
                "ppl_ref": 5.00,
                "ppl_delta_pct": 1.2,
                "logit_cos": 0.985,
                "top1_agree_pct": 89.5,
                "quality_index": 76.0,
                "quant_bpw": 3.45,
                "quant_tier": "IQ3_S",
            },
            gates_ok=True,
            notes="Optane DAX + 110 GiB Zone-A _R4",
        )
        record_entry(
            fp,
            track="qwen4-35b-iq3s",
            run="qwen4-vram-1",
            commit="aabb002",
            status="accepted",
            metrics={
                "c1_decode": 110.0,
                "c4_aggregate": 240.0,
                "c8_aggregate": 320.0,
                "prefill_4096": 2400.0,
                "prefill_32000": 1800.0,
                "peak_vram_mib": 19200.0,
                "peak_sys_ram_gib": 12.0,
                "optane_max_media_c": 60.0,
                "ddr4_dimm_max_c": 58.0,
                "optane_all_ok": True,
                "engram_enabled": True,
                "kld_mean": 0.022,
                "ppl_delta_pct": 1.4,
                "logit_cos": 0.982,
                "top1_agree_pct": 87.0,
                "quality_index": 64.0,
                "quant_bpw": 3.55,
            },
            gates_ok=True,
            notes="Pure VRAM Qwen4-35B-A3B",
        )
        record_entry(
            fp,
            track="glm53-flash-iq4xs",
            run="glm53f-dom-1",
            commit="aabb003",
            status="accepted",
            metrics={
                "c1_decode": 20.0,
                "c4_aggregate": 28.0,
                "prefill_4096": 700.0,
                "prefill_32000": 680.0,
                "peak_vram_mib": 20500.0,
                "peak_sys_ram_gib": 115.0,
                "optane_max_media_c": 70.0,
                "ddr4_dimm_max_c": 68.0,
                "optane_all_ok": True,
                "zone_b_spill_gib": 0.0,
                "optane_read_gb_s": 3.5,
                "kld_mean": 0.030,
                "ppl_delta_pct": 1.8,
                "logit_cos": 0.981,
                "top1_agree_pct": 86.0,
                "quality_index": 62.0,
            },
            gates_ok=True,
            notes="Dominated by both dsv41-iq3s-off and qwen4-35b-iq3s",
        )

        # Ledger import helper (including fidelity & thermal fields)
        ledger_p.write_text(
            json.dumps({
                "name": "dsv-run-1",
                "ok": True,
                "c1_decode": 24.0,
                "c4_aggregate": 35.0,
                "prefill_4096": 480.0,
                "prefill_32000": 440.0,
                "peak_vram_mib": 20800.0,
                "peak_sys_ram_gib": 105.0,
                "hw_end": {"optane_max_media_c": 66.0, "ddr4_dimm_max_c": 64.0, "optane_all_ok": True},
                "fidelity": {"kld_mean": 0.04, "ppl_delta_pct": 2.1, "quality_index": 70.0},
            }) + "\n",
            encoding="utf-8",
        )
        lrow = json.loads(ledger_p.read_text(encoding="utf-8").strip())
        m, g_ok = ledger_row_to_metrics(lrow)
        assert m["ddr4_dimm_max_c"] == 64.0 and m["kld_mean"] == 0.04 and m["quality_index"] == 70.0, m
        record_entry(fp, track="dsv41-iq2xxs", run="dsv-run-1", commit="1234abc", status="baseline", metrics=m, gates_ok=g_ok)
        record_entry(
            fp,
            track="dsv41-http-off",
            run="http-off-base",
            commit="49f2b57",
            status="baseline",
            metrics={"c1_decode": 17.61, "c4_aggregate": 22.83, "prefill_4096": 702.7, "prefill_32000": 839.8, "peak_vram_mib": 20752.0, "peak_sys_ram_gib": 26.9, "optane_max_media_c": 71.0},
            gates_ok=True,
        )
        record_entry(
            fp,
            track="dsv41-http-hybrid",
            run="http-hyb-base",
            commit="49f2b57",
            status="baseline",
            metrics={"c1_decode": 20.14, "prefill_4096": 790.0, "prefill_32000": 834.9, "peak_vram_mib": 20836.0, "peak_sys_ram_gib": 25.5, "optane_max_media_c": 72.0, "spec_accept_rate_pct": 77.57},
            gates_ok=True,
        )

        rows = load_entries(fp)
        errs, summary = validate_entries(rows)
        assert not errs, f"unexpected errors: {errs}"
        assert "hy4-sq128-off" in summary and "dsv41-iq2xxs" in summary
        assert "dsv41-http-off" in summary and "dsv41-http-hybrid" in summary
        assert "dsv41-iq3s-off" in summary and "qwen4-35b-iq3s" in summary

        # --require-fidelity catches legacy accepted entries lacking fidelity metrics
        fid_errs, _ = validate_entries(rows, require_fidelity=True)
        assert any("quant-fidelity metric" in e for e in fid_errs), fid_errs

        # Verify 2D Pareto dominance on (c1_decode, eff_quality)
        pareto = {p["track"]: p for p in compute_pareto(summary)}
        assert pareto["dsv41-iq3s-off"]["pareto_optimal"] is True, pareto
        assert pareto["qwen4-35b-iq3s"]["pareto_optimal"] is True, pareto
        assert pareto["glm53-flash-iq4xs"]["pareto_optimal"] is False, pareto
        assert "dsv41-iq3s-off" in pareto["glm53-flash-iq4xs"]["dominated_by"], pareto

        md_text = render_markdown(rows)
        md.write_text(md_text, encoding="utf-8")
        assert "acc-2" in md_text and "rej-3" in md_text and "dsv-run-1" in md_text
        assert "http-off-base" in md_text and "http-hyb-base" in md_text
        assert "Quant-Fidelity & Intelligence x Speed Pareto" in md_text and "FRONTIER" in md_text

        # render --check verifies FRONTIER.md freshness
        assert main(["render", "--file", str(fp), "--out", str(md), "--check"]) == 0
        assert main(["check-render", "--file", str(fp), "--out", str(md)]) == 0
        md.write_text(md_text + "\nstale drift\n", encoding="utf-8")
        assert main(["render", "--file", str(fp), "--out", str(md), "--check"]) == 1
        md.write_text(md_text, encoding="utf-8")

        ascii_out = render_ascii_curve(rows)
        assert "hy4-sq128-off" in ascii_out and "dsv41-iq2xxs" in ascii_out
        assert "dsv41-http-off" in ascii_out and "dsv41-http-hybrid" in ascii_out

        html_text = render_html_viewer(rows)
        html_out.write_text(html_text, encoding="utf-8")
        assert "<svg" in html_text and "<script src=" not in html_text and "<link href=" not in html_text
        assert "IQxC1=" in html_text
        assert "pareto-svg" in html_text and "pareto-pt" in html_text and "2D Intelligence" in html_text
        assert 'data-pareto="frontier"' in html_text and 'data-pareto="dominated"' in html_text

        # Paradigm §6 Decision Inbox (GOAL.md parsing + CLI + zero-dep HTML)
        goal_p = tmp / "GOAL.md"
        goal_p.write_text(
            "\n".join(
                [
                    "# GOAL.md",
                    "### DeepSeek-V4.1-Flash Rungs",
                    "| Rung | Target Track | Objective & Machine-Checkable Exit Criterion | Status |",
                    "| --- | --- | --- | --- |",
                    "| `D3` | `dsv41-iq2xxs` | Live HTTP qual | DONE (`39.133`) |",
                    "| `D4` | `dsv41-http-off`, `dsv41-http-hybrid` | Lift c1 >= 34.0 | **OPEN / PARTIAL** (live c1 open) |",
                    "",
                    "### Registered Multi-Model Tracks",
                    "| Track(s) | Crate | Memory Tier | Quant / Fidelity Caps | Status |",
                    "| --- | --- | --- | --- | --- |",
                    "| `qfn-iq3s-dflash2` | `ti-qwen4` | VRAM+Zone-A | IQ3_S | **DEPLOYED PROD** (FRONTIER.jsonl fidelity baseline pending) |",
                    "| `inkling2-mini-iq3s` | `ti-inkling2` | Pure VRAM | IQ3_S | STAGE 0-2 ONBOARDED (Stage 3 live pending) |",
                    "| `kimi-k3` | rejected | OOM | infeasible | REJECTED |",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        inbox_items = build_decision_inbox(rows, goal_path=goal_p)
        cats_seen = {it["category"] for it in inbox_items}
        assert "open_rung" in cats_seen, cats_seen
        assert "missing_baseline" in cats_seen, cats_seen
        assert "missing_fidelity" in cats_seen, cats_seen
        assert "stage3_onboarding" in cats_seen, cats_seen
        assert "rejected_dead_end" in cats_seen, cats_seen
        assert any(it["id"] == "rung:D4" and it["priority"] == "P0" for it in inbox_items), inbox_items
        assert any(it["id"] == "missing_baseline:qfn-iq3s-dflash2" and it["priority"] == "P0" for it in inbox_items), inbox_items
        assert any(it["id"] == "stage3_onboarding:inkling2-mini-iq3s" and it["priority"] == "P2" for it in inbox_items), inbox_items
        assert any(it["id"] == "fidelity:hy4-sq128-off" for it in inbox_items), inbox_items
        assert any(it["id"] == "rejected:hy4-sq128-off:rej-3" for it in inbox_items), inbox_items
        assert not any(it["id"] == "fidelity:dsv41-iq3s-off" for it in inbox_items), inbox_items

        inbox_cli = render_inbox_cli(inbox_items)
        assert "TIBERIUS-INFER DECISION INBOX" in inbox_cli and "Close Rung D4" in inbox_cli, inbox_cli

        inbox_html_p = tmp / "inbox.html"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_inb = main(["inbox", "--file", str(fp), "--goal", str(goal_p), "--html", str(inbox_html_p)])
        assert rc_inb == 0, rc_inb
        assert "TIBERIUS-INFER DECISION INBOX" in buf.getvalue() and "Wrote interactive HTML Decision Inbox" in buf.getvalue()
        inbox_html = inbox_html_p.read_text(encoding="utf-8")
        assert "<script src=" not in inbox_html and "<link href=" not in inbox_html
        assert "localStorage" in inbox_html and "toggleDeferCurrent" in inbox_html
        assert "e.key === 'j'" in inbox_html and "e.key === 'k'" in inbox_html and "e.key === 'd'" in inbox_html
        assert "Close Rung D4" in inbox_html

        # Calibrated 3.45 bpw QFN IQ3_S caps
        for qfn_t in ("qfn-iq3s", "qfn-iq3s-dflash2"):
            assert TRACKS[qfn_t]["kld_max"] == 0.11, TRACKS[qfn_t]
            assert TRACKS[qfn_t]["ppl_delta_max_pct"] == 5.0, TRACKS[qfn_t]
            assert TRACKS[qfn_t]["logit_cos_min"] == 0.97, TRACKS[qfn_t]

        # Provisional native GLM-5.3 EXLR8/EXL3 744B tracks
        for glm_t, exp_kld, exp_ppl, exp_cos, exp_top1, exp_bw in (
            ("glm53-exlr8-up1", 0.07, 2.0, 0.98, 90.0, 13.8),
            ("glm53-exlr8-bit332", 0.10, 3.0, 0.97, 88.0, 11.5),
            ("glm53-exlr8-hxh", 0.09, 2.5, 0.97, 89.0, 11.5),
            ("glm53-exl3-mixedk", 0.12, 4.5, 0.96, 85.0, 8.0),
        ):
            spec = TRACKS[glm_t]
            assert spec["crate"] == "ti-glm53" and spec["formula"] == "dsv41", spec
            assert spec["zone_b_spill_max_gib"] == 0.0 and spec["ref_quality_index"] == 77.0, spec
            assert spec["kld_max"] == exp_kld and spec["ppl_delta_max_pct"] == exp_ppl, spec
            assert spec["logit_cos_min"] == exp_cos and spec["top1_agree_min"] == exp_top1, spec
            assert spec["optane_read_max_gb_s"] == exp_bw, spec

        # Provisional native NemoChonk MXFP4 tracks (Nano-95B + Flash-422B)
        for nc_t, exp_tier, exp_q, exp_bw in (
            ("nemochonk-nano-mxfp4", "vram+zone-a", 73.5, None),
            ("nemochonk-nano-mxfp4-mtp", "vram+zone-a", 73.5, None),
            ("nemochonk-nano-mxfp4-mtp-nemosand", "vram+zone-a+optane-dax", 73.5, None),
            ("nemochonk-flash-mxfp4", "vram+zone-a+optane-dax", 78.0, 11.0),
            ("nemochonk-flash-mxfp4-mtp", "vram+zone-a+optane-dax", 78.0, 11.0),
        ):
            spec = TRACKS[nc_t]
            assert spec["crate"] == "ti-nemochonk" and spec["formula"] == "dsv41", spec
            assert spec["quant_tier"] == "MXFP4" and spec["memory_tier"] == exp_tier, spec
            assert spec["zone_b_spill_max_gib"] == 0.0 and spec["ref_quality_index"] == exp_q, spec
            assert spec["kld_max"] == 0.03 and spec["ppl_delta_max_pct"] == 1.5, spec
            assert spec["logit_cos_min"] == 0.98 and spec["top1_agree_min"] == 85.0, spec
            assert spec.get("optane_read_max_gb_s") == exp_bw, spec
        for muse_t in ("muse-glimmer-30b-q4k", "muse-glimmer-30b-q4k-dflash2"):
            spec = TRACKS[muse_t]
            assert spec["crate"] == "ti-muse" and spec["formula"] == "dsv41", spec
            assert spec["quant_tier"] == "UD-Q4_K_XL" and spec["memory_tier"] == "pure-vram", spec
            assert spec["zone_b_spill_max_gib"] == 0.0 and spec["ref_quality_index"] == 68.0, spec
            assert spec["kld_max"] == 0.03 and spec["ppl_delta_max_pct"] == 1.5, spec
            assert spec["logit_cos_min"] == 0.98 and spec["top1_agree_min"] == 85.0, spec
        spec_mh = TRACKS["muse-glimmer-30b-q4k-hermes-lora"]
        assert spec_mh["crate"] == "ti-muse" and spec_mh["formula"] == "dsv41", spec_mh
        assert spec_mh["quant_tier"] == "UD-Q4_K_XL" and spec_mh["memory_tier"] == "pure-vram", spec_mh
        assert spec_mh["zone_b_spill_max_gib"] == 0.0 and spec_mh["ref_quality_index"] == 70.0, spec_mh
        assert spec_mh["kld_max"] == 0.03 and spec_mh["ppl_delta_max_pct"] == 1.5, spec_mh
        assert spec_mh["logit_cos_min"] == 0.98 and spec_mh["top1_agree_min"] == 85.0, spec_mh
        for muse_gsq_t in ("muse-glimmer-30b-gsq-iq3s", "muse-glimmer-30b-gsq-iq3s-dflash2"):
            spec = TRACKS[muse_gsq_t]
            assert spec["crate"] == "ti-muse" and spec["formula"] == "dsv41", spec
            assert spec["quant_tier"] == "GSQ-RCO-IQ3_S" and spec["memory_tier"] == "pure-vram", spec
            assert spec["zone_b_spill_max_gib"] == 0.0 and spec["ref_quality_index"] == 68.0, spec
            assert spec["kld_max"] == 0.05 and spec["ppl_delta_max_pct"] == 2.5, spec
            assert spec["logit_cos_min"] == 0.97 and spec["top1_agree_min"] == 85.0, spec
        for hy41_t in ("hy41-flash-q5km-off", "hy41-flash-q5km-dfly21"):
            spec = TRACKS[hy41_t]
            assert spec["crate"] == "ti-hy4" and spec["formula"] == "dsv41", spec
            assert spec["quant_tier"] == "Q5_K_M" and spec["memory_tier"] == "vram+zone-a+optane-engram", spec
            assert spec["require_engram"] is True and spec["zone_b_spill_max_gib"] == 0.0, spec
            assert spec["kld_max"] == 0.03 and spec["ppl_delta_max_pct"] == 1.5, spec
            assert spec["logit_cos_min"] == 0.98 and spec["top1_agree_min"] == 85.0, spec
        for hy41_q3_t in ("hy41-flash-ista-q3ks-off", "hy41-flash-ista-q3ks-dfly21"):
            spec = TRACKS[hy41_q3_t]
            assert spec["crate"] == "ti-hy4" and spec["formula"] == "dsv41", spec
            assert spec["quant_tier"] == "GSQ-RCO-Q3_K_S" and spec["memory_tier"] == "vram+zone-a+optane-engram", spec
            assert spec["require_engram"] is True and spec["zone_b_spill_max_gib"] == 0.0, spec
            assert spec["kld_max"] == 0.05 and spec["ppl_delta_max_pct"] == 2.5, spec
            assert spec["logit_cos_min"] == 0.97 and spec["top1_agree_min"] == 80.0, spec
        for hy41_q2_t in ("hy41-flash-ista-q2kxl-off", "hy41-flash-ista-q2kxl-dfly21"):
            spec = TRACKS[hy41_q2_t]
            assert spec["crate"] == "ti-hy4" and spec["formula"] == "dsv41", spec
            assert spec["quant_tier"] == "GSQ-RCO-Q2_K_XL" and spec["memory_tier"] == "vram+zone-a+optane-engram", spec
            assert spec["require_engram"] is True and spec["zone_b_spill_max_gib"] == 0.0, spec
            assert spec["kld_max"] == 0.12 and spec["ppl_delta_max_pct"] == 6.0, spec
            assert spec["logit_cos_min"] == 0.95 and spec["top1_agree_min"] == 75.0, spec

        # inbox --next (CLI + JSON + category filter)
        buf_next = io.StringIO()
        with contextlib.redirect_stdout(buf_next):
            rc_next = main(["inbox", "--file", str(fp), "--goal", str(goal_p), "--next"])
        assert rc_next == 0, rc_next
        next_cli = buf_next.getvalue()
        assert next_cli.startswith("NEXT DECISION [P0]"), next_cli
        assert "cmd:" in next_cli and next_cli.count("NEXT DECISION") == 1, next_cli

        buf_next_json = io.StringIO()
        with contextlib.redirect_stdout(buf_next_json):
            rc_nj = main(["inbox", "--file", str(fp), "--goal", str(goal_p), "--next", "--json"])
        assert rc_nj == 0, rc_nj
        next_obj = json.loads(buf_next_json.getvalue())
        assert isinstance(next_obj, dict) and next_obj["id"] == inbox_items[0]["id"], next_obj
        assert next_obj["next_action"] == inbox_items[0]["next_action"], next_obj

        buf_cat_json = io.StringIO()
        with contextlib.redirect_stdout(buf_cat_json):
            rc_cj = main([
                "inbox", "--file", str(fp), "--goal", str(goal_p),
                "--category", "stage3_onboarding", "--next", "--json",
            ])
        assert rc_cj == 0, rc_cj
        cat_obj = json.loads(buf_cat_json.getvalue())
        assert isinstance(cat_obj, dict) and cat_obj["category"] == "stage3_onboarding", cat_obj

    print("frontier self-test PASSED (schema, unknown-track, watchdog/optane/engram, Pareto HTML, Decision Inbox CLI+HTML+--next)")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    path = Path(args.file)
    try:
        rows = load_entries(path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    errors, summary = validate_entries(
        rows,
        tolerance=args.tolerance,
        require_fidelity=getattr(args, "require_fidelity", False),
    )
    if errors:
        print(f"FRONTIER CHECK FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"FRONTIER CHECK PASSED ({len(rows)} entries across {len(summary)} tracks):")
    for track, info in summary.items():
        b = info["best"]
        c = info["counts"]
        pct = f" ({info['ceiling_pct']:.1f}% ceiling)" if info["ceiling_pct"] is not None else ""
        print(
            f"  {track:22s} best={b['score']:6.3f}{pct:16s} run={b['run']} "
            f"[base={c.get('baseline',0)} acc={c.get('accepted',0)} rej={c.get('rejected',0)}]"
        )
    return 0


def cmd_pareto(args: argparse.Namespace) -> int:
    path = Path(args.file)
    try:
        rows = load_entries(path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    errors, summary = validate_entries(rows)
    if errors:
        print("ERROR: invalid frontier:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    pareto_rows = compute_pareto(summary)
    if args.json:
        print(json.dumps(pareto_rows, indent=2))
        return 0
    print(f"{'track':24s} {'quant':10s} {'c1':>7s} {'score':>7s} {'kld':>7s} {'dPPL%':>7s} {'effQ':>6s} {'IQxC1':>7s} {'pareto':10s}")
    for pr in pareto_rows:
        p_lbl = "FRONTIER" if pr["pareto_optimal"] is True else ("dominated" if pr["pareto_optimal"] is False else "unscored")
        print(
            f"{pr['track']:24s} {str(pr['quant_tier']):10s} {_fmt(pr['c1_decode']):>7s} {pr['score']:7.3f} "
            f"{_fmt(pr['kld_mean'], digits=4):>7s} {_fmt(pr['ppl_delta_pct'], digits=2):>7s} "
            f"{_fmt(pr['eff_quality'], digits=1):>6s} {_fmt(pr['iq_c1'], digits=2):>7s} {p_lbl:10s}"
        )
    return 0


def cmd_tracks(args: argparse.Namespace) -> int:
    filtered: Dict[str, Dict[str, Any]] = {}
    for name, spec in TRACKS.items():
        if args.crate and spec.get("crate") != args.crate:
            continue
        if args.tier and spec.get("memory_tier") != args.tier:
            continue
        filtered[name] = spec
    if args.json:
        print(json.dumps(filtered, indent=2))
        return 0
    print(f"{'track':24s} {'crate':12s} {'quant':11s} {'formula':7s} {'kld_max':>7s} {'dPPL':>6s} {'tier'}")
    for name, spec in filtered.items():
        kmax = _fmt(spec.get("kld_max"), digits=3)
        pmax = _fmt(spec.get("ppl_delta_max_pct"), "%", digits=1)
        print(
            f"{name:24s} {str(spec.get('crate', '-')):12s} {str(spec.get('quant_tier', '-')):11s} "
            f"{str(spec.get('formula', '-')):7s} {kmax:>7s} {pmax:>6s} {spec.get('memory_tier', '-')}"
        )
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    path = Path(args.file)
    metrics: Dict[str, Any] = {}
    gates_ok: bool = not args.gates_fail
    if args.from_ledger:
        lp = Path(args.from_ledger)
        found = None
        for line in lp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("name") == args.ledger_name:
                found = obj
        if found is None:
            print(f"ERROR: run {args.ledger_name!r} not found in {lp}", file=sys.stderr)
            return 1
        metrics, ledger_ok = ledger_row_to_metrics(found)
        if not args.gates_ok and not args.gates_fail:
            gates_ok = ledger_ok
    if args.metrics_json:
        extra = json.loads(args.metrics_json)
        if not isinstance(extra, dict):
            print("ERROR: --metrics-json must be a JSON object", file=sys.stderr)
            return 1
        metrics.update(extra)
    try:
        entry = record_entry(
            frontier_path=path,
            track=args.track,
            run=args.run,
            commit=args.commit,
            status=args.status,
            metrics=metrics,
            gates_ok=gates_ok,
            score=args.score,
            model=args.model,
            notes=args.notes or "",
            source=args.source or "",
            ts=args.ts,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"RECORDED {entry['track']} {entry['run']} ({entry['status']}) score={entry['score']:.3f}")
    if args.render:
        rows = load_entries(path)
        out_md = Path(args.md_out)
        out_md.write_text(render_markdown(rows), encoding="utf-8")
        print(f"RENDERED {out_md}")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    path = Path(args.file)
    rows = load_entries(path)
    errors, _ = validate_entries(rows)
    if errors:
        print("ERROR: refusing to render invalid frontier:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    rendered = render_markdown(rows)
    out = Path(args.out)
    if getattr(args, "check", False):
        if not out.is_file():
            print(f"ERROR: frontier markdown missing: {out} (run `./scripts/frontier.py render`)", file=sys.stderr)
            return 1
        if out.read_text(encoding="utf-8") != rendered:
            print(f"ERROR: {out} is out of date with {path} (run `./scripts/frontier.py render`)", file=sys.stderr)
            return 1
        print(f"FRONTIER RENDER CHECK PASSED ({out} matches {path}, {len(rows)} entries)")
        return 0
    out.write_text(rendered, encoding="utf-8")
    print(f"Rendered {out} ({len(rows)} entries)")
    return 0


def cmd_curve(args: argparse.Namespace) -> int:
    path = Path(args.file)
    rows = load_entries(path)
    errors, _ = validate_entries(rows)
    if errors:
        print("ERROR: invalid frontier:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(render_ascii_curve(rows, track_filter=args.track, width=args.width, height=args.height), end="")
    if args.html:
        html_path = Path(args.html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(render_html_viewer(rows, track_filter=args.track), encoding="utf-8")
        print(f"Wrote interactive HTML frontier viewer to {html_path}")
    return 0


def cmd_inbox(args: argparse.Namespace) -> int:
    path = Path(args.file)
    try:
        rows = load_entries(path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    errors, _ = validate_entries(rows)
    if errors:
        print("ERROR: invalid frontier:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    goal_path = Path(args.goal) if args.goal else DEFAULT_GOAL
    items = build_decision_inbox(rows, goal_path=goal_path)
    cat = getattr(args, "category", None)
    filtered = [it for it in items if not cat or it["category"] == cat]
    if getattr(args, "next_only", False):
        top = select_next_decision(items, category_filter=cat)
        if args.json:
            print(json.dumps(top, indent=2))
        else:
            print(render_inbox_next_cli(top), end="")
        if args.html:
            html_path = Path(args.html)
            html_path.parent.mkdir(parents=True, exist_ok=True)
            html_path.write_text(
                render_inbox_html([top] if top is not None else [], goal_path=goal_path, frontier_path=path),
                encoding="utf-8",
            )
            print(f"Wrote interactive HTML Decision Inbox to {html_path}")
        return 0
    if args.json:
        print(json.dumps(filtered, indent=2))
    else:
        print(render_inbox_cli(items, category_filter=cat), end="")
    if args.html:
        html_path = Path(args.html)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(
            render_inbox_html(filtered, goal_path=goal_path, frontier_path=path),
            encoding="utf-8",
        )
        print(f"Wrote interactive HTML Decision Inbox to {html_path}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="tiberius-infer frontier & loss-curve tracker")
    parser.add_argument("--self-test", action="store_true", help="Run isolated self-tests")
    sub = parser.add_subparsers(dest="cmd")

    p_chk = sub.add_parser("check", help="Validate FRONTIER.jsonl schema, caps, fidelity, and monotonicity")
    p_chk.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_chk.add_argument("--tolerance", type=float, default=0.0)
    p_chk.add_argument(
        "--require-fidelity",
        action="store_true",
        help="Require quant-fidelity metrics (kld_mean, ppl_delta_pct, or logit_cos) on all accepted runs",
    )

    p_rec = sub.add_parser("record", help="Append a verified run to FRONTIER.jsonl")
    p_rec.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_rec.add_argument("--track", required=True)
    p_rec.add_argument("--run", required=True)
    p_rec.add_argument("--commit", required=True)
    p_rec.add_argument("--status", choices=VALID_STATUSES, default="accepted")
    p_rec.add_argument("--score", type=float, default=None)
    p_rec.add_argument("--model", default=None)
    p_rec.add_argument("--metrics-json", default=None)
    p_rec.add_argument("--from-ledger", default=None)
    p_rec.add_argument("--ledger-name", default=None)
    p_rec.add_argument("--gates-ok", action="store_true")
    p_rec.add_argument("--gates-fail", action="store_true")
    p_rec.add_argument("--notes", default="")
    p_rec.add_argument("--source", default="")
    p_rec.add_argument("--ts", default=None)
    p_rec.add_argument("--render", action="store_true")
    p_rec.add_argument("--md-out", default=str(DEFAULT_MARKDOWN))

    p_ren = sub.add_parser("render", help="Regenerate FRONTIER.md from FRONTIER.jsonl (or --check freshness)")
    p_ren.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_ren.add_argument("--out", default=str(DEFAULT_MARKDOWN))
    p_ren.add_argument("--check", action="store_true", help="Exit non-zero if FRONTIER.md differs from rendered output")

    p_chk_ren = sub.add_parser("check-render", help="Verify FRONTIER.md matches FRONTIER.jsonl render output")
    p_chk_ren.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_chk_ren.add_argument("--out", default=str(DEFAULT_MARKDOWN))

    p_cur = sub.add_parser("curve", help="Render ASCII frontier curves and optional HTML/SVG viewer")
    p_cur.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_cur.add_argument("--track", default=None)
    p_cur.add_argument("--width", type=int, default=56)
    p_cur.add_argument("--height", type=int, default=10)
    p_cur.add_argument("--html", default=None, help="Output path for self-contained SVG/HTML viewer")

    p_par = sub.add_parser("pareto", help="Compute Intelligence x Speed & quant-fidelity 2D Pareto frontier")
    p_par.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_par.add_argument("--json", action="store_true")

    p_trk = sub.add_parser("tracks", help="List registered multi-model frontier tracks and fidelity gates")
    p_trk.add_argument("--crate", default=None)
    p_trk.add_argument("--tier", default=None)
    p_trk.add_argument("--json", action="store_true")

    p_inb = sub.add_parser("inbox", help="Paradigm §6 Superhuman-style Decision Inbox (CLI + keyboard HTML)")
    p_inb.add_argument("--file", default=str(DEFAULT_FRONTIER))
    p_inb.add_argument("--goal", default=str(DEFAULT_GOAL))
    p_inb.add_argument(
        "--category",
        choices=tuple(k for k, _ in INBOX_CATEGORIES),
        default=None,
        help="Optional category filter",
    )
    p_inb.add_argument("--html", default=None, help="Output path for self-contained keyboard-driven HTML Decision Inbox")
    p_inb.add_argument("--json", action="store_true", help="Emit decision queue as JSON")
    p_inb.add_argument("--next", dest="next_only", action="store_true", help="Emit only the single top-priority actionable decision and command")

    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.cmd == "check":
        return cmd_check(args)
    if args.cmd == "record":
        return cmd_record(args)
    if args.cmd == "render":
        return cmd_render(args)
    if args.cmd == "check-render":
        args.check = True
        return cmd_render(args)
    if args.cmd == "curve":
        return cmd_curve(args)
    if args.cmd == "pareto":
        return cmd_pareto(args)
    if args.cmd == "tracks":
        return cmd_tracks(args)
    if args.cmd == "inbox":
        return cmd_inbox(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
