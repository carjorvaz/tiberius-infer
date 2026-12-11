#!/usr/bin/env python3
"""Pure-float64 quant-fidelity evaluator (KLD, PPL, cosine, top-1) for tiberius-infer.

Zero external dependencies (Python 3.12+ stdlib only):
  - Computes pure-float64 kld_mean, kld_p99, ppl_wikitext2, ppl_ref, ppl_delta_pct,
    logit_cos, top1_agree_pct, n_tokens, quant_tier, quant_bpw
  - Supports offline JSON logit/logprob dumps (--ref-logits / --cand-logits),
    headerless raw little-endian BF16 [N x V] binary dumps (--ref-bf16-bin /
    --cand-bf16-bin / --passage-json / --vocab-size), precomputed metrics JSON
    (--metrics-json, e.g. from ti-qwen4-parity --eval-bf16-ref), or live
    OpenAI / llama.cpp logprob endpoints (--ref-url / --cand-url)
  - Enforces frontier.TRACKS[track] caps via --gate-track <track>
  - Optional --merge-ledger and --export-frontier integration with FRONTIER.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

DEFAULT_CALIBRATION_PROMPTS: list[str] = [
    "In computer architecture, memory bandwidth between DRAM and compute units often governs sparse inference latency because",
    "The theorem states that every finite dimensional vector space over a field admits a basis, which implies that",
    "During the autumn of 1894, maritime records from the northern harbor noted an unusual shift in tidal currents along",
]

_MISSING_LOGPROB_FLOOR_DROP = 4.0
DEFAULT_BF16_VOCAB_SIZE = 248320
_BF16_LUT: tuple[float, ...] | None = None


def _bf16_lut() -> tuple[float, ...]:
    global _BF16_LUT
    if _BF16_LUT is None:
        packed = struct.pack("<65536I", *(u << 16 for u in range(65536)))
        _BF16_LUT = struct.unpack("<65536f", packed)
    return _BF16_LUT


def f32_to_bf16_u16(val: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (bits & 0x7F800000) == 0x7F800000:
        high = (bits >> 16) & 0xFFFF
        if (bits & 0x007FFFFF) != 0:
            return high | 0x0040
        return high
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16) & 0xFFFF


def encode_bf16_row_le(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}H", *(f32_to_bf16_u16(v) for v in values))


def decode_bf16_row_le(raw: bytes, vocab_size: int) -> list[float]:
    expected = vocab_size * 2
    if len(raw) != expected:
        raise ValueError(f"bf16 row byte length mismatch: got {len(raw)}, expected {expected}")
    lut = _bf16_lut()
    u16s = struct.unpack(f"<{vocab_size}H", raw)
    return list(map(lut.__getitem__, u16s))


def _parse_int_id_list(raw: Any, label: str) -> list[int]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{label}: expected non-empty list of integer token IDs")
    out: list[int] = []
    for idx, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{label}[{idx}]: expected non-negative int, got {item!r}")
        out.append(item)
    return out


def _extract_passage_ids(entry: Any, label: str) -> list[int]:
    if isinstance(entry, list):
        return _parse_int_id_list(entry, label)
    if isinstance(entry, dict):
        if "ids" in entry:
            return _parse_int_id_list(entry["ids"], f"{label}.ids")
        if "token_ids" in entry:
            return _parse_int_id_list(entry["token_ids"], f"{label}.token_ids")
    raise ValueError(f"{label}: missing 'ids' or 'token_ids' array")


def load_passage_ids(path: Path, passage_name: str | None = None) -> tuple[str, list[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    fallback = path.stem
    if isinstance(data, list):
        return (passage_name or fallback), _parse_int_id_list(data, str(path))
    if not isinstance(data, dict) or not data:
        raise ValueError(f"passage json {path} must be a non-empty JSON object or list")

    if passage_name is not None:
        if passage_name in data:
            return passage_name, _extract_passage_ids(data[passage_name], f"{path}:{passage_name}")
        if isinstance(data.get("ids"), list) or isinstance(data.get("token_ids"), list):
            return passage_name, _extract_passage_ids(data, str(path))
        raise ValueError(f"passage {passage_name!r} not found in {path}; available keys={sorted(data.keys())}")

    if isinstance(data.get("ids"), list) or isinstance(data.get("token_ids"), list):
        return fallback, _extract_passage_ids(data, str(path))
    if len(data) == 1:
        k, v = next(iter(data.items()))
        return str(k), _extract_passage_ids(v, f"{path}:{k}")
    raise ValueError(
        f"passage json {path} has multiple entries {sorted(data.keys())}; pass --passage-name <name>"
    )


def _score_dense_row_f64(
    r_vec: list[float],
    c_vec: list[float],
    target_id: int | None,
    tok_idx: int,
) -> tuple[float, float, bool, tuple[float, float] | None]:
    if not r_vec or len(r_vec) != len(c_vec):
        raise ValueError(f"token {tok_idx}: vocab length mismatch ref={len(r_vec)} vs cand={len(c_vec)}")
    max_r = max(r_vec)
    max_c = max(c_vec)
    isfinite = math.isfinite
    if not (isfinite(max_r) and isfinite(max_c)):
        raise ValueError(f"non-finite logit value at token {tok_idx}")

    exp = math.exp
    sum_exp_r = 0.0
    sum_exp_c = 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for rv, cv in zip(r_vec, c_vec):
        if not (isfinite(rv) and isfinite(cv)):
            raise ValueError(f"non-finite logit value at token {tok_idx}")
        sum_exp_r += exp(rv - max_r)
        sum_exp_c += exp(cv - max_c)
        dot += rv * cv
        na += rv * rv
        nb += cv * cv

    lse_r = max_r + math.log(sum_exp_r)
    lse_c = max_c + math.log(sum_exp_c)

    kld_t = 0.0
    for rv, cv in zip(r_vec, c_vec):
        lr = rv - lse_r
        p = exp(lr)
        if p > 0.0:
            kld_t += p * (lr - (cv - lse_c))
    if kld_t < 0.0:
        kld_t = 0.0

    if na == 0.0 and nb == 0.0:
        cos_t = 1.0
    elif na == 0.0 or nb == 0.0:
        cos_t = 0.0
    else:
        cos_t = max(-1.0, min(1.0, dot / (math.sqrt(na) * math.sqrt(nb))))

    top1_hit = r_vec.index(max_r) == c_vec.index(max_c)

    nll_pair: tuple[float, float] | None = None
    if target_id is not None:
        if not (0 <= target_id < len(r_vec)):
            raise ValueError(f"token {tok_idx}: target_id {target_id} out of range [0, {len(r_vec)})")
        nll_pair = (-(r_vec[target_id] - lse_r), -(c_vec[target_id] - lse_c))
    return kld_t, cos_t, top1_hit, nll_pair


def compute_bf16_bin_fidelity(
    ref_bin_path: Path,
    cand_bin_path: Path,
    passage_ids: list[int] | None = None,
    vocab_size: int | None = None,
    begin: int = 0,
    end: int | None = None,
    quant_tier: str | None = None,
    quant_bpw: float | None = None,
    passage_name: str | None = None,
) -> dict[str, Any]:
    ref_size = ref_bin_path.stat().st_size
    cand_size = cand_bin_path.stat().st_size

    eff_vocab = vocab_size
    if eff_vocab is None:
        if passage_ids is not None and len(passage_ids) > 0:
            denom = len(passage_ids) * 2
            if ref_size == 0 or ref_size % denom != 0:
                raise ValueError(
                    f"cannot infer vocab_size from ref_bin={ref_size} B and {len(passage_ids)} passage tokens"
                )
            eff_vocab = ref_size // denom
        else:
            eff_vocab = DEFAULT_BF16_VOCAB_SIZE
    if eff_vocab <= 0:
        raise ValueError(f"vocab_size must be positive, got {eff_vocab}")

    row_bytes = eff_vocab * 2
    if ref_size == 0 or ref_size % row_bytes != 0:
        raise ValueError(f"ref bf16 bin size {ref_size} B is not a positive multiple of row_bytes={row_bytes}")
    if cand_size == 0 or cand_size % row_bytes != 0:
        raise ValueError(f"cand bf16 bin size {cand_size} B is not a positive multiple of row_bytes={row_bytes}")

    ref_rows = ref_size // row_bytes
    cand_rows = cand_size // row_bytes
    if passage_ids is not None:
        if ref_rows != len(passage_ids):
            raise ValueError(f"ref bf16 rows ({ref_rows}) != passage token count ({len(passage_ids)})")
        for idx, tid in enumerate(passage_ids):
            if not (0 <= tid < eff_vocab):
                raise ValueError(f"passage token[{idx}]={tid} out of vocab range [0, {eff_vocab})")

    eff_end = ref_rows if end is None else end
    if begin < 0 or begin >= eff_end or eff_end > ref_rows:
        raise ValueError(f"invalid eval range [{begin}, {eff_end}) for ref_rows={ref_rows}")

    n_eval = eff_end - begin
    if cand_rows == ref_rows:
        cand_start_row = begin
    elif cand_rows == n_eval:
        cand_start_row = 0
    else:
        raise ValueError(
            f"cand bf16 rows ({cand_rows}) matches neither ref_rows ({ref_rows}) nor slice length ({n_eval})"
        )

    klds: list[float] = []
    coss: list[float] = []
    nlls_ref: list[float] = []
    nlls_cand: list[float] = []
    top1_hits = 0

    with ref_bin_path.open("rb") as rf, cand_bin_path.open("rb") as cf:
        rf.seek(begin * row_bytes)
        cf.seek(cand_start_row * row_bytes)
        for tok_idx in range(begin, eff_end):
            ref_raw = rf.read(row_bytes)
            cand_raw = cf.read(row_bytes)
            r_vec = decode_bf16_row_le(ref_raw, eff_vocab)
            c_vec = decode_bf16_row_le(cand_raw, eff_vocab)
            tgt_id = (
                passage_ids[tok_idx + 1]
                if (passage_ids is not None and tok_idx + 1 < len(passage_ids))
                else None
            )
            kld_t, cos_t, hit, nll_pair = _score_dense_row_f64(r_vec, c_vec, tgt_id, tok_idx)
            klds.append(kld_t)
            coss.append(cos_t)
            if hit:
                top1_hits += 1
            if nll_pair is not None:
                nlls_ref.append(nll_pair[0])
                nlls_cand.append(nll_pair[1])

    kld_mean = round(sum(klds) / n_eval, 6)
    kld_p99 = round(percentile_f64(klds, 99.0), 6)
    logit_cos = round(sum(coss) / n_eval, 6)
    top1_agree_pct = round(100.0 * top1_hits / n_eval, 2)

    ppl_ref: float | None = None
    ppl_cand: float | None = None
    ppl_delta_pct: float | None = None
    if nlls_ref and len(nlls_ref) == len(nlls_cand):
        mean_nll_ref = sum(nlls_ref) / len(nlls_ref)
        mean_nll_cand = sum(nlls_cand) / len(nlls_cand)
        ppl_ref_raw = math.exp(min(mean_nll_ref, 700.0))
        ppl_cand_raw = math.exp(min(mean_nll_cand, 700.0))
        ppl_ref = round(ppl_ref_raw, 4)
        ppl_cand = round(ppl_cand_raw, 4)
        if ppl_ref_raw > 0.0:
            ppl_delta_pct = round(100.0 * (ppl_cand_raw - ppl_ref_raw) / ppl_ref_raw, 3)

    out: dict[str, Any] = {
        "n_tokens": n_eval,
        "n_ppl_tokens": len(nlls_ref),
        "vocab_size": eff_vocab,
        "begin": begin,
        "end": eff_end,
        "kld_mean": kld_mean,
        "kld_p99": kld_p99,
        "ppl_wikitext2": ppl_cand,
        "ppl_ref": ppl_ref,
        "ppl_delta_pct": ppl_delta_pct,
        "logit_cos": logit_cos,
        "top1_agree_pct": top1_agree_pct,
        "quant_tier": quant_tier,
        "quant_bpw": round(float(quant_bpw), 3) if quant_bpw is not None else None,
    }
    if passage_name is not None:
        out["passage"] = passage_name
    return out


def load_precomputed_metrics(
    path_str: str,
    quant_tier: str | None = None,
    quant_bpw: float | None = None,
) -> dict[str, Any]:
    raw_text = sys.stdin.read() if path_str == "-" else Path(path_str).read_text(encoding="utf-8")
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"--metrics-json payload must be a JSON object, got {type(data).__name__}")
    out: dict[str, Any] = {
        "n_tokens": int(data["n_tokens"]) if data.get("n_tokens") is not None else None,
        "kld_mean": float(data["kld_mean"]) if data.get("kld_mean") is not None else None,
        "kld_p99": float(data["kld_p99"]) if data.get("kld_p99") is not None else None,
        "ppl_wikitext2": float(data["ppl_wikitext2"]) if data.get("ppl_wikitext2") is not None else None,
        "ppl_ref": float(data["ppl_ref"]) if data.get("ppl_ref") is not None else None,
        "ppl_delta_pct": float(data["ppl_delta_pct"]) if data.get("ppl_delta_pct") is not None else None,
        "logit_cos": float(data["logit_cos"]) if data.get("logit_cos") is not None else None,
        "top1_agree_pct": float(data["top1_agree_pct"]) if data.get("top1_agree_pct") is not None else None,
        "quant_tier": quant_tier if quant_tier is not None else data.get("quant_tier"),
        "quant_bpw": (
            round(float(quant_bpw), 3)
            if quant_bpw is not None
            else (round(float(data["quant_bpw"]), 3) if data.get("quant_bpw") is not None else None)
        ),
    }
    for extra in ("passage", "vocab_size", "begin", "end", "n_ppl_tokens"):
        if extra in data and data[extra] is not None:
            out[extra] = data[extra]
    if out["kld_mean"] is None and out["ppl_delta_pct"] is None and out["logit_cos"] is None:
        raise ValueError(f"--metrics-json {path_str} missing fidelity metrics (kld_mean/ppl_delta_pct/logit_cos)")
    return out


def log_softmax_f64(values: list[float]) -> list[float]:
    if not values:
        raise ValueError("empty logit vector")
    m = max(values)
    if not math.isfinite(m):
        raise ValueError(f"non-finite logit value: {m}")
    acc = 0.0
    for v in values:
        if not math.isfinite(v):
            raise ValueError(f"non-finite logit value: {v}")
        acc += math.exp(v - m)
    lse = m + math.log(acc)
    return [v - lse for v in values]


def kl_divergence_dense_f64(ref_logits: list[float], cand_logits: list[float]) -> float:
    if len(ref_logits) != len(cand_logits):
        raise ValueError(f"vocab length mismatch: ref={len(ref_logits)} vs cand={len(cand_logits)}")
    lp_ref = log_softmax_f64(ref_logits)
    lp_cand = log_softmax_f64(cand_logits)
    kld = 0.0
    for lr, lc in zip(lp_ref, lp_cand):
        p = math.exp(lr)
        if p > 0.0:
            kld += p * (lr - lc)
    return 0.0 if kld < 0.0 else kld


def cosine_similarity_f64(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"vector length mismatch: {len(a)} vs {len(b)}")
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    cos = dot / (math.sqrt(na) * math.sqrt(nb))
    return max(-1.0, min(1.0, cos))


def argmax_index(values: list[float]) -> int:
    if not values:
        raise ValueError("empty vector for argmax")
    best_idx = 0
    best_val = values[0]
    for i in range(1, len(values)):
        if values[i] > best_val:
            best_val = values[i]
            best_idx = i
    return best_idx


def percentile_f64(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    rank = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return s[lo]
    frac = rank - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _align_sparse_distributions(
    ref_map: dict[str, float],
    cand_map: dict[str, float],
) -> tuple[list[float], list[float], list[str]]:
    keys = sorted(set(ref_map.keys()) | set(cand_map.keys()))
    if not keys:
        raise ValueError("empty sparse logprob distributions")
    all_vals = [float(v) for v in ref_map.values()] + [float(v) for v in cand_map.values()]
    floor_val = min(all_vals) - _MISSING_LOGPROB_FLOOR_DROP
    r_vec = [float(ref_map[k]) if k in ref_map else floor_val for k in keys]
    c_vec = [float(cand_map[k]) if k in cand_map else floor_val for k in keys]
    return r_vec, c_vec, keys


def _normalize_step_record(raw: Any) -> dict[str, Any]:
    if isinstance(raw, list):
        return {"kind": "dense", "logits": [float(x) for x in raw]}
    if not isinstance(raw, dict):
        raise ValueError(f"unsupported step record type: {type(raw).__name__}")

    rec: dict[str, Any] = {}
    if "logits" in raw and isinstance(raw["logits"], list):
        rec["kind"] = "dense"
        rec["logits"] = [float(x) for x in raw["logits"]]
    elif "logprobs" in raw and isinstance(raw["logprobs"], dict):
        rec["kind"] = "sparse"
        rec["logprobs"] = {str(k): float(v) for k, v in raw["logprobs"].items()}
    elif "top_logprobs" in raw and isinstance(raw["top_logprobs"], list):
        lp_map: dict[str, float] = {}
        for item in raw["top_logprobs"]:
            if isinstance(item, dict) and "token" in item and "logprob" in item:
                lp_map[str(item["token"])] = float(item["logprob"])
        rec["kind"] = "sparse"
        rec["logprobs"] = lp_map
    elif "probs" in raw and isinstance(raw["probs"], list):
        lp_map = {}
        for item in raw["probs"]:
            if isinstance(item, dict):
                tok_k = str(item.get("tok_str", item.get("id", "")))
                if "logprob" in item and item["logprob"] is not None:
                    lp_map[tok_k] = float(item["logprob"])
                elif "prob" in item and item["prob"] is not None:
                    p = max(1e-12, float(item["prob"]))
                    lp_map[tok_k] = math.log(p)
        rec["kind"] = "sparse"
        rec["logprobs"] = lp_map
    else:
        raise ValueError(f"step record missing 'logits', 'logprobs', 'top_logprobs', or 'probs': {list(raw.keys())}")

    if "target_id" in raw and raw["target_id"] is not None:
        rec["target_id"] = int(raw["target_id"])
    if "target_token" in raw and raw["target_token"] is not None:
        rec["target_token"] = str(raw["target_token"])
    elif "token" in raw and raw["token"] is not None:
        rec["target_token"] = str(raw["token"])
    if "target_logprob" in raw and raw["target_logprob"] is not None:
        rec["target_logprob"] = float(raw["target_logprob"])
    elif "logprob" in raw and raw["logprob"] is not None:
        rec["target_logprob"] = float(raw["logprob"])
    return rec


def parse_dump_payload(data: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta: dict[str, Any] = {}
    if isinstance(data, list):
        return [_normalize_step_record(item) for item in data], meta
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object or list, got {type(data).__name__}")

    for mk in ("quant_tier", "quant_bpw", "model", "quality_index"):
        if mk in data and data[mk] is not None:
            meta[mk] = data[mk]

    if "tokens" in data and isinstance(data["tokens"], list):
        return [_normalize_step_record(item) for item in data["tokens"]], meta
    if "steps" in data and isinstance(data["steps"], list):
        return [_normalize_step_record(item) for item in data["steps"]], meta
    if "logits" in data and isinstance(data["logits"], list):
        raw_logits = data["logits"]
        target_ids = data.get("target_ids")
        target_lps = data.get("target_logprobs")
        steps: list[dict[str, Any]] = []
        for idx, vec in enumerate(raw_logits):
            rec = _normalize_step_record(vec)
            if isinstance(target_ids, list) and idx < len(target_ids) and target_ids[idx] is not None:
                rec["target_id"] = int(target_ids[idx])
            if isinstance(target_lps, list) and idx < len(target_lps) and target_lps[idx] is not None:
                rec["target_logprob"] = float(target_lps[idx])
            steps.append(rec)
        return steps, meta
    if "items" in data and isinstance(data["items"], list):
        steps = []
        for item in data["items"]:
            if isinstance(item, dict) and isinstance(item.get("completion_probabilities"), list):
                for cp in item["completion_probabilities"]:
                    steps.append(_normalize_step_record(cp))
        if steps:
            return steps, meta
    raise ValueError(f"unrecognized logit dump structure; keys={sorted(data.keys())}")


def load_logit_dump(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return parse_dump_payload(data)


def parse_openai_logprobs_response(resp_obj: dict[str, Any]) -> list[dict[str, Any]]:
    choices = resp_obj.get("choices") or []
    if not choices:
        return []
    ch0 = choices[0]
    lp_obj = ch0.get("logprobs")
    if not isinstance(lp_obj, dict):
        return []
    steps: list[dict[str, Any]] = []
    if isinstance(lp_obj.get("content"), list):
        for item in lp_obj["content"]:
            if not isinstance(item, dict):
                continue
            lp_map: dict[str, float] = {}
            for tl in item.get("top_logprobs") or []:
                if isinstance(tl, dict) and "token" in tl and "logprob" in tl:
                    lp_map[str(tl["token"])] = float(tl["logprob"])
            tok_str = str(item.get("token", ""))
            tok_lp = item.get("logprob")
            if tok_lp is not None and tok_str and tok_str not in lp_map:
                lp_map[tok_str] = float(tok_lp)
            if lp_map:
                rec: dict[str, Any] = {"kind": "sparse", "logprobs": lp_map}
                if tok_str:
                    rec["target_token"] = tok_str
                if tok_lp is not None:
                    rec["target_logprob"] = float(tok_lp)
                steps.append(rec)
    elif isinstance(lp_obj.get("top_logprobs"), list):
        tokens_l = lp_obj.get("tokens") or []
        tok_lps = lp_obj.get("token_logprobs") or []
        for idx, tdict in enumerate(lp_obj["top_logprobs"]):
            if not isinstance(tdict, dict) or not tdict:
                continue
            lp_map = {str(k): float(v) for k, v in tdict.items()}
            rec = {"kind": "sparse", "logprobs": lp_map}
            if idx < len(tokens_l) and tokens_l[idx] is not None:
                rec["target_token"] = str(tokens_l[idx])
            if idx < len(tok_lps) and tok_lps[idx] is not None:
                rec["target_logprob"] = float(tok_lps[idx])
            steps.append(rec)
    return steps


def parse_llamacpp_completion_response(resp_obj: dict[str, Any]) -> list[dict[str, Any]]:
    comp_probs = resp_obj.get("completion_probabilities")
    if not isinstance(comp_probs, list):
        return []
    steps: list[dict[str, Any]] = []
    for item in comp_probs:
        if not isinstance(item, dict):
            continue
        rec = _normalize_step_record(item)
        content_tok = item.get("content")
        if content_tok is not None and "target_token" not in rec:
            rec["target_token"] = str(content_tok)
        steps.append(rec)
    return steps


def _http_post_json(url: str, payload: dict[str, Any], api_key: str | None = None, timeout: float = 300.0) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_endpoint_steps(
    base_url: str,
    prompts: list[str],
    model: str = "default",
    max_tokens: int = 32,
    top_k: int = 20,
    endpoint_mode: str = "auto",
    api_key: str | None = None,
    timeout: float = 300.0,
) -> list[dict[str, Any]]:
    base = base_url.rstrip("/")
    all_steps: list[dict[str, Any]] = []
    for prompt in prompts:
        steps: list[dict[str, Any]] = []
        if endpoint_mode in ("auto", "openai"):
            try:
                obj = _http_post_json(
                    base + "/v1/chat/completions",
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "seed": 42,
                        "stream": False,
                        "logprobs": True,
                        "top_logprobs": top_k,
                    },
                    api_key=api_key,
                    timeout=timeout,
                )
                steps = parse_openai_logprobs_response(obj)
            except Exception:
                if endpoint_mode == "openai":
                    raise
        if not steps and endpoint_mode in ("auto", "llamacpp"):
            obj = _http_post_json(
                base + "/completion",
                {
                    "prompt": prompt,
                    "n_predict": max_tokens,
                    "temperature": 0.0,
                    "seed": 42,
                    "n_probs": top_k,
                    "stream": False,
                },
                api_key=api_key,
                timeout=timeout,
            )
            steps = parse_llamacpp_completion_response(obj)
        all_steps.extend(steps)
    return all_steps


def compute_fidelity_metrics(
    ref_steps: list[dict[str, Any]],
    cand_steps: list[dict[str, Any]],
    quant_tier: str | None = None,
    quant_bpw: float | None = None,
) -> dict[str, Any]:
    if not ref_steps or not cand_steps:
        raise ValueError(f"need non-empty step lists (ref={len(ref_steps)}, cand={len(cand_steps)})")
    n = min(len(ref_steps), len(cand_steps))
    klds: list[float] = []
    coss: list[float] = []
    nlls_ref: list[float] = []
    nlls_cand: list[float] = []
    top1_hits = 0

    for idx in range(n):
        r = ref_steps[idx]
        c = cand_steps[idx]
        if r["kind"] == "dense" and c["kind"] == "dense":
            r_vec = r["logits"]
            c_vec = c["logits"]
            kld_t = kl_divergence_dense_f64(r_vec, c_vec)
            cos_t = cosine_similarity_f64(r_vec, c_vec)
            if argmax_index(r_vec) == argmax_index(c_vec):
                top1_hits += 1

            tgt_id = r.get("target_id", c.get("target_id"))
            if tgt_id is not None:
                if not (0 <= tgt_id < len(r_vec)):
                    raise ValueError(f"step {idx}: target_id {tgt_id} out of range [0, {len(r_vec)})")
                lp_r = log_softmax_f64(r_vec)
                lp_c = log_softmax_f64(c_vec)
                nlls_ref.append(-lp_r[tgt_id])
                nlls_cand.append(-lp_c[tgt_id])
            elif "target_logprob" in r and "target_logprob" in c:
                nlls_ref.append(-float(r["target_logprob"]))
                nlls_cand.append(-float(c["target_logprob"]))
        elif r["kind"] == "sparse" and c["kind"] == "sparse":
            r_vec, c_vec, keys = _align_sparse_distributions(r["logprobs"], c["logprobs"])
            kld_t = kl_divergence_dense_f64(r_vec, c_vec)
            cos_t = cosine_similarity_f64(r_vec, c_vec)
            if argmax_index(r_vec) == argmax_index(c_vec):
                top1_hits += 1

            if "target_logprob" in r and "target_logprob" in c:
                nlls_ref.append(-float(r["target_logprob"]))
                nlls_cand.append(-float(c["target_logprob"]))
            else:
                tgt_tok = r.get("target_token", c.get("target_token"))
                if tgt_tok is not None and tgt_tok in keys:
                    t_idx = keys.index(tgt_tok)
                    lp_r = log_softmax_f64(r_vec)
                    lp_c = log_softmax_f64(c_vec)
                    nlls_ref.append(-lp_r[t_idx])
                    nlls_cand.append(-lp_c[t_idx])
        else:
            raise ValueError(f"step {idx}: mismatched step kinds ref={r['kind']!r} vs cand={c['kind']!r}")

        klds.append(kld_t)
        coss.append(cos_t)

    kld_mean = round(sum(klds) / n, 6)
    kld_p99 = round(percentile_f64(klds, 99.0), 6)
    logit_cos = round(sum(coss) / n, 6)
    top1_agree_pct = round(100.0 * top1_hits / n, 2)

    ppl_ref: float | None = None
    ppl_cand: float | None = None
    ppl_delta_pct: float | None = None
    if nlls_ref and len(nlls_ref) == len(nlls_cand):
        mean_nll_ref = sum(nlls_ref) / len(nlls_ref)
        mean_nll_cand = sum(nlls_cand) / len(nlls_cand)
        ppl_ref_raw = math.exp(min(mean_nll_ref, 700.0))
        ppl_cand_raw = math.exp(min(mean_nll_cand, 700.0))
        ppl_ref = round(ppl_ref_raw, 4)
        ppl_cand = round(ppl_cand_raw, 4)
        if ppl_ref_raw > 0.0:
            ppl_delta_pct = round(100.0 * (ppl_cand_raw - ppl_ref_raw) / ppl_ref_raw, 3)

    out: dict[str, Any] = {
        "n_tokens": n,
        "kld_mean": kld_mean,
        "kld_p99": kld_p99,
        "ppl_wikitext2": ppl_cand,
        "ppl_ref": ppl_ref,
        "ppl_delta_pct": ppl_delta_pct,
        "logit_cos": logit_cos,
        "top1_agree_pct": top1_agree_pct,
        "quant_tier": quant_tier,
        "quant_bpw": round(float(quant_bpw), 3) if quant_bpw is not None else None,
    }
    return out


def gate_against_track(metrics: dict[str, Any], track: str) -> dict[str, Any]:
    import frontier  # noqa: E402

    spec = frontier.TRACKS.get(track)
    if spec is None:
        raise ValueError(f"unknown frontier track {track!r}")

    violations: list[str] = []
    kld_max = spec.get("kld_max")
    if kld_max is not None and metrics.get("kld_mean") is not None:
        if float(metrics["kld_mean"]) > float(kld_max):
            violations.append(f"kld_mean {metrics['kld_mean']:.6f} > kld_max {float(kld_max):.4f}")

    ppl_max = spec.get("ppl_delta_max_pct")
    if ppl_max is not None and metrics.get("ppl_delta_pct") is not None:
        if float(metrics["ppl_delta_pct"]) > float(ppl_max):
            violations.append(f"ppl_delta_pct {metrics['ppl_delta_pct']:.3f}% > ppl_delta_max_pct {float(ppl_max):.2f}%")

    cos_min = spec.get("logit_cos_min")
    if cos_min is not None and metrics.get("logit_cos") is not None:
        if float(metrics["logit_cos"]) < float(cos_min):
            violations.append(f"logit_cos {metrics['logit_cos']:.6f} < logit_cos_min {float(cos_min):.4f}")

    top1_min = spec.get("top1_agree_min")
    if top1_min is not None and metrics.get("top1_agree_pct") is not None:
        if float(metrics["top1_agree_pct"]) < float(top1_min):
            violations.append(f"top1_agree_pct {metrics['top1_agree_pct']:.2f}% < top1_agree_min {float(top1_min):.1f}%")

    ff, measured = frontier.compute_fidelity_factor(metrics)
    ref_q = spec.get("ref_quality_index")
    eff_q = round(float(ref_q) * ff, 2) if ref_q is not None else None
    return {
        "track": track,
        "ok": len(violations) == 0,
        "violations": violations,
        "fidelity_factor": ff,
        "fidelity_measured": measured,
        "ref_quality_index": ref_q,
        "eff_quality": eff_q,
    }


def merge_fidelity_into_ledger(
    ledger_path: Path,
    run_name: str,
    fidelity: dict[str, Any],
    gate_ok: bool | None = None,
) -> dict[str, Any]:
    lines = [ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [json.loads(ln) for ln in lines]
    match_idx: int | None = None
    for idx, row in enumerate(rows):
        if row.get("name") == run_name:
            match_idx = idx
    if match_idx is None:
        raise ValueError(f"run {run_name!r} not found in ledger {ledger_path}")

    clean_fid = {k: v for k, v in fidelity.items() if v is not None}
    target = rows[match_idx]
    target["fidelity"] = clean_fid
    if gate_ok is False:
        flags = list(target.get("flags") or [])
        if "FIDELITY_GATE_FAIL" not in flags:
            flags.append("FIDELITY_GATE_FAIL")
        target["flags"] = sorted(set(flags))
        target["ok"] = False

    tmp_path = ledger_path.with_suffix(ledger_path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    os.replace(tmp_path, ledger_path)
    return target


def _load_prompts(prompts_file: str | None, extra_prompts: list[str] | None) -> list[str]:
    out: list[str] = []
    if prompts_file:
        p = Path(prompts_file)
        raw = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".json":
            obj = json.loads(raw)
            if isinstance(obj, list):
                out.extend(str(x) for x in obj)
        elif p.suffix.lower() == ".jsonl":
            for ln in raw.splitlines():
                if ln.strip():
                    item = json.loads(ln)
                    if isinstance(item, dict) and "prompt" in item:
                        out.append(str(item["prompt"]))
                    else:
                        out.append(str(item))
        else:
            out.extend(ln.strip() for ln in raw.splitlines() if ln.strip())
    if extra_prompts:
        out.extend(extra_prompts)
    return out or list(DEFAULT_CALIBRATION_PROMPTS)


def _self_test() -> int:
    import bench_common  # noqa: E402
    import frontier  # noqa: E402

    # 1. Identical dense logits -> exact 0 KLD, cos=1, top1=100%, ppl_delta=0
    dense_ref = [
        {"kind": "dense", "logits": [2.5, 0.5, -1.0, 0.1], "target_id": 0},
        {"kind": "dense", "logits": [-0.3, 3.1, 0.2, -1.5], "target_id": 1},
    ]
    res_id = compute_fidelity_metrics(dense_ref, dense_ref, quant_tier="IQ3_S", quant_bpw=3.45)
    assert res_id["n_tokens"] == 2
    assert res_id["kld_mean"] == 0.0 and res_id["kld_p99"] == 0.0, res_id
    assert res_id["logit_cos"] == 1.0 and res_id["top1_agree_pct"] == 100.0, res_id
    assert res_id["ppl_delta_pct"] == 0.0 and res_id["ppl_ref"] == res_id["ppl_wikitext2"], res_id
    assert res_id["quant_tier"] == "IQ3_S" and res_id["quant_bpw"] == 3.45, res_id

    # 2. Analytic 2-class KLD: P=(0.5, 0.5), Q=(0.75, 0.25) -> D_KL = 0.5 * ln(4/3)
    expected_kld = 0.5 * math.log(4.0 / 3.0)
    r_bin = [{"kind": "dense", "logits": [0.0, 0.0], "target_id": 1}]
    c_bin = [{"kind": "dense", "logits": [math.log(3.0), 0.0], "target_id": 1}]
    res_bin = compute_fidelity_metrics(r_bin, c_bin)
    assert abs(res_bin["kld_mean"] - expected_kld) < 1e-5, (res_bin["kld_mean"], expected_kld)
    # P(y=1)=0.5 -> ppl_ref=2.0; Q(y=1)=0.25 -> ppl_cand=4.0 -> +100% ppl_delta
    assert abs(res_bin["ppl_ref"] - 2.0) < 1e-4 and abs(res_bin["ppl_wikitext2"] - 4.0) < 1e-4, res_bin
    assert abs(res_bin["ppl_delta_pct"] - 100.0) < 1e-3, res_bin

    # 3. kld_p99 tail detection over 100 tokens (98 clean + 2 tail outliers)
    r_100 = [{"kind": "dense", "logits": [2.0, 0.0, -1.0], "target_id": 0} for _ in range(100)]
    c_100 = [{"kind": "dense", "logits": [2.0, 0.0, -1.0], "target_id": 0} for _ in range(98)] + [
        {"kind": "dense", "logits": [-1.0, 2.0, 0.0], "target_id": 0} for _ in range(2)
    ]
    res_100 = compute_fidelity_metrics(r_100, c_100)
    assert res_100["n_tokens"] == 100 and res_100["top1_agree_pct"] == 98.0, res_100
    assert res_100["kld_p99"] > res_100["kld_mean"] and res_100["kld_p99"] > 0.0, res_100

    # 4. OpenAI & llama.cpp logprobs response parsers
    oai_resp = {
        "choices": [
            {
                "logprobs": {
                    "content": [
                        {
                            "token": " Paris",
                            "logprob": -0.05,
                            "top_logprobs": [
                                {"token": " Paris", "logprob": -0.05},
                                {"token": " Lyon", "logprob": -3.2},
                            ],
                        }
                    ]
                }
            }
        ]
    }
    oai_steps = parse_openai_logprobs_response(oai_resp)
    assert len(oai_steps) == 1 and oai_steps[0]["target_token"] == " Paris", oai_steps

    llama_resp = {
        "completion_probabilities": [
            {
                "content": " Lisbon",
                "probs": [
                    {"tok_str": " Lisbon", "prob": 0.96},
                    {"tok_str": " Porto", "prob": 0.04},
                ],
            }
        ]
    }
    llama_steps = parse_llamacpp_completion_response(llama_resp)
    assert len(llama_steps) == 1 and llama_steps[0]["target_token"] == " Lisbon", llama_steps
    res_sp = compute_fidelity_metrics(llama_steps, llama_steps)
    assert res_sp["kld_mean"] == 0.0 and res_sp["top1_agree_pct"] == 100.0 and res_sp["logit_cos"] == 1.0, res_sp

    # 5. Track gating (pass & fail) + offline JSON dump + merge-ledger + export-frontier
    g_pass = gate_against_track(res_id, "qfn-iq3s-dflash2")
    assert g_pass["ok"] is True and g_pass["violations"] == [] and g_pass["fidelity_factor"] == 1.0, g_pass
    assert g_pass["ref_quality_index"] == 71.0 and g_pass["eff_quality"] == 71.0, g_pass

    bad_fid = {
        "n_tokens": 64,
        "kld_mean": 0.15,
        "kld_p99": 0.40,
        "ppl_wikitext2": 5.6,
        "ppl_ref": 5.0,
        "ppl_delta_pct": 12.0,
        "logit_cos": 0.91,
        "top1_agree_pct": 65.0,
    }
    g_fail = gate_against_track(bad_fid, "qfn-iq3s-dflash2")
    assert g_fail["ok"] is False and len(g_fail["violations"]) == 4, g_fail

    with tempfile.TemporaryDirectory(prefix="eval_fidelity_test_") as td:
        tmp = Path(td)
        ref_p = tmp / "ref.json"
        cand_p = tmp / "cand.json"
        ref_p.write_text(
            json.dumps(
                {
                    "logits": [[3.0, 0.2, -1.0], [-0.5, 2.8, 0.1]],
                    "target_ids": [0, 1],
                }
            ),
            encoding="utf-8",
        )
        cand_p.write_text(
            json.dumps(
                {
                    "quant_tier": "IQ3_S",
                    "quant_bpw": 3.45,
                    "logits": [[2.95, 0.25, -0.95], [-0.48, 2.75, 0.12]],
                    "target_ids": [0, 1],
                }
            ),
            encoding="utf-8",
        )

        lp = tmp / "qwen4_ledger.jsonl"
        lp.write_text(
            json.dumps(
                {
                    "name": "qfn-cand-1",
                    "track": "qfn-iq3s-dflash2",
                    "model": "qwen3.8-flash-next",
                    "ok": True,
                    "c1_decode": 42.0,
                    "c4_aggregate": 64.0,
                    "prefill_4096": 1100.0,
                    "prefill_32000": 900.0,
                    "peak_vram_mib": 20900.0,
                    "peak_sys_ram_gib": 72.0,
                    "hw_end": {"optane_max_media_c": 67.0, "optane_all_ok": True, "ddr4_dimm_max_c": 66.0},
                    "metrics": {"zone_b_spill_gib": 0.0, "vram_hit_pct": 65.0, "engram_enabled": True},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        fp = tmp / "FRONTIER.jsonl"
        rc = main(
            [
                "--ref-logits",
                str(ref_p),
                "--cand-logits",
                str(cand_p),
                "--gate-track",
                "qfn-iq3s-dflash2",
                "--merge-ledger",
                str(lp),
                "--ledger-name",
                "qfn-cand-1",
                "--export-frontier",
                str(fp),
                "--commit",
                "cafe123",
                "--notes",
                "fidelity self-test",
            ]
        )
        assert rc == 0, f"expected rc=0, got {rc}"
        rows = frontier.load_entries(fp)
        errs, summary = frontier.validate_entries(rows)
        assert not errs and "qfn-iq3s-dflash2" in summary, (errs, summary)
        m_out = summary["qfn-iq3s-dflash2"]["best"]["metrics"]
        assert m_out["quant_tier"] == "IQ3_S" and m_out["kld_mean"] < 0.01 and m_out["top1_agree_pct"] == 100.0, m_out

        # Ensure CLI returns non-zero when fidelity gate fails
        bad_cand_p = tmp / "bad_cand.json"
        bad_cand_p.write_text(
            json.dumps({"logits": [[-2.0, 4.0, 1.0], [3.5, -2.0, 0.0]], "target_ids": [0, 1]}),
            encoding="utf-8",
        )
        rc_fail = main(
            [
                "--ref-logits",
                str(ref_p),
                "--cand-logits",
                str(bad_cand_p),
                "--gate-track",
                "qfn-iq3s-dflash2",
            ]
        )
        assert rc_fail == 1, f"expected rc=1 on gate failure, got {rc_fail}"
        assert bench_common.VRAM_CAP_MIB == 21_504.0

        # 6. BF16 codec RNE round-trip + passage JSON parser (all shapes)
        assert f32_to_bf16_u16(0.0) == 0x0000 and f32_to_bf16_u16(-0.0) == 0x8000
        assert f32_to_bf16_u16(1.0) == 0x3F80 and f32_to_bf16_u16(-2.0) == 0xC000
        assert f32_to_bf16_u16(1.0 + 2.0**-8) == 0x3F80  # tie to even
        assert f32_to_bf16_u16(1.0 + 3.0 * 2.0**-8) == 0x3F82  # tie to even
        rt_vals = [0.0, 1.0, -2.5, 3.25, -0.125, 16.0]
        assert decode_bf16_row_le(encode_bf16_row_le(rt_vals), len(rt_vals)) == rt_vals

        p_short = tmp / "short.passage.json"
        p_short.write_text(
            json.dumps({"short": {"text": "hello", "ids": [0, 1, 2, 3]}}),
            encoding="utf-8",
        )
        assert load_passage_ids(p_short) == ("short", [0, 1, 2, 3])

        p_long = tmp / "long4k.passage.json"
        p_long.write_text(json.dumps({"long4k": {"ids": [3, 2, 1, 0]}}), encoding="utf-8")
        assert load_passage_ids(p_long) == ("long4k", [3, 2, 1, 0])

        p_flat = tmp / "flat.passage.json"
        p_flat.write_text(json.dumps({"token_ids": [1, 0, 2]}), encoding="utf-8")
        assert load_passage_ids(p_flat)[1] == [1, 0, 2]

        p_bare = tmp / "bare.passage.json"
        p_bare.write_text(json.dumps([2, 1, 0]), encoding="utf-8")
        assert load_passage_ids(p_bare)[1] == [2, 1, 0]

        # 7. Synthetic BF16 binary logit dumps match exact pure-f64 reference metrics
        # Exact BF16-representable values (dyadic rationals) so BF16 == f64 with zero quant noise
        ref_rows_bf16 = [
            [2.0, 0.5, -1.0, 0.0],
            [-0.5, 3.0, 0.25, -1.5],
            [0.0, 0.0, 2.5, -0.5],
            [1.5, -1.0, 0.0, 2.0],
        ]
        cand_rows_bf16 = [
            [2.0, 0.75, -1.0, 0.0],
            [-0.25, 2.75, 0.25, -1.5],
            [0.0, 0.25, 2.25, -0.5],
            [1.5, -1.0, 0.0, 2.0],
        ]
        ref_bin_p = tmp / "short.reference.bin"
        cand_bin_p = tmp / "short.cand.bin"
        ref_bin_p.write_bytes(b"".join(encode_bf16_row_le(r) for r in ref_rows_bf16))
        cand_bin_p.write_bytes(b"".join(encode_bf16_row_le(c) for c in cand_rows_bf16))

        # Identical BF16 ref vs ref -> exact 0 KLD, cos=1, top1=100%, ppl_delta=0
        bf16_id = compute_bf16_bin_fidelity(
            ref_bin_p, ref_bin_p, passage_ids=[0, 1, 2, 3], vocab_size=4, quant_tier="IQ3_S", quant_bpw=3.45
        )
        assert bf16_id["n_tokens"] == 4 and bf16_id["n_ppl_tokens"] == 3, bf16_id
        assert bf16_id["kld_mean"] == 0.0 and bf16_id["kld_p99"] == 0.0, bf16_id
        assert bf16_id["logit_cos"] == 1.0 and bf16_id["top1_agree_pct"] == 100.0, bf16_id
        assert bf16_id["ppl_delta_pct"] == 0.0 and bf16_id["ppl_ref"] == bf16_id["ppl_wikitext2"], bf16_id

        # Teacher-forced target_ids: row t predicts ids[t+1] -> targets [1, 2, 3, None]
        expected_steps_r = [
            {"kind": "dense", "logits": ref_rows_bf16[0], "target_id": 1},
            {"kind": "dense", "logits": ref_rows_bf16[1], "target_id": 2},
            {"kind": "dense", "logits": ref_rows_bf16[2], "target_id": 3},
            {"kind": "dense", "logits": ref_rows_bf16[3]},
        ]
        expected_steps_c = [
            {"kind": "dense", "logits": cand_rows_bf16[0], "target_id": 1},
            {"kind": "dense", "logits": cand_rows_bf16[1], "target_id": 2},
            {"kind": "dense", "logits": cand_rows_bf16[2], "target_id": 3},
            {"kind": "dense", "logits": cand_rows_bf16[3]},
        ]
        ref_dense = compute_fidelity_metrics(expected_steps_r, expected_steps_c, quant_tier="IQ3_S", quant_bpw=3.45)
        bf16_eval = compute_bf16_bin_fidelity(
            ref_bin_p, cand_bin_p, passage_ids=[0, 1, 2, 3], vocab_size=None, quant_tier="IQ3_S", quant_bpw=3.45
        )
        for mk in (
            "n_tokens",
            "kld_mean",
            "kld_p99",
            "ppl_ref",
            "ppl_wikitext2",
            "ppl_delta_pct",
            "logit_cos",
            "top1_agree_pct",
            "quant_tier",
            "quant_bpw",
        ):
            assert bf16_eval[mk] == ref_dense[mk], (mk, bf16_eval[mk], ref_dense[mk])

        # Sliced cand dump (--begin 1 --end 3) matches full cand slice
        cand_slice_p = tmp / "short.cand.slice.bin"
        cand_slice_p.write_bytes(b"".join(encode_bf16_row_le(c) for c in cand_rows_bf16[1:3]))
        bf16_sl_full = compute_bf16_bin_fidelity(
            ref_bin_p, cand_bin_p, passage_ids=[0, 1, 2, 3], vocab_size=4, begin=1, end=3
        )
        bf16_sl_cut = compute_bf16_bin_fidelity(
            ref_bin_p, cand_slice_p, passage_ids=[0, 1, 2, 3], vocab_size=4, begin=1, end=3
        )
        assert bf16_sl_full == bf16_sl_cut and bf16_sl_cut["n_tokens"] == 2 and bf16_sl_cut["n_ppl_tokens"] == 2

        # End-to-end CLI with --ref-bf16-bin + --cand-bf16-bin + --passage-json -> --out -> --metrics-json
        bf16_report_p = tmp / "bf16_report.json"
        rc_bf16 = main(
            [
                "--ref-bf16-bin",
                str(ref_bin_p),
                "--cand-bf16-bin",
                str(cand_bin_p),
                "--passage-json",
                str(p_short),
                "--vocab-size",
                "4",
                "--quant-tier",
                "IQ3_S",
                "--quant-bpw",
                "3.45",
                "--gate-track",
                "qfn-iq3s-dflash2",
                "--out",
                str(bf16_report_p),
            ]
        )
        assert rc_bf16 == 0, f"expected rc=0 for bf16 CLI, got {rc_bf16}"
        rep_bf16 = json.loads(bf16_report_p.read_text(encoding="utf-8"))
        assert rep_bf16["passage"] == "short" and rep_bf16["gate"]["ok"] is True, rep_bf16

        fp2 = tmp / "FRONTIER_bf16.jsonl"
        rc_mjson = main(
            [
                "--metrics-json",
                str(bf16_report_p),
                "--gate-track",
                "qfn-iq3s-dflash2",
                "--merge-ledger",
                str(lp),
                "--ledger-name",
                "qfn-cand-1",
                "--export-frontier",
                str(fp2),
                "--commit",
                "beef456",
                "--notes",
                "bf16 metrics-json self-test",
            ]
        )
        assert rc_mjson == 0, f"expected rc=0 for --metrics-json CLI, got {rc_mjson}"
        rows2 = frontier.load_entries(fp2)
        errs2, sum2 = frontier.validate_entries(rows2)
        assert not errs2 and "qfn-iq3s-dflash2" in sum2, (errs2, sum2)

        # Reject non-finite BF16 values explicitly
        nan_bin_p = tmp / "nan.bin"
        nan_bin_p.write_bytes(struct.pack("<4H", 0x7FC0, 0x3F80, 0x0000, 0x0000))
        try:
            compute_bf16_bin_fidelity(nan_bin_p, nan_bin_p, vocab_size=4)
            raise AssertionError("expected ValueError on NaN BF16 logit")
        except ValueError:
            pass

    print("eval_fidelity self-test PASSED (pure-f64 KLD/PPL/cos/top1, BF16 bin, parsers, track gates, ledger+frontier export)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pure-float64 quant-fidelity evaluator for tiberius-infer")
    ap.add_argument("--self-test", action="store_true", help="Run isolated self-tests")
    ap.add_argument("--ref-logits", default=None, help="Offline reference JSON logit/logprob dump")
    ap.add_argument("--cand-logits", default=None, help="Offline candidate JSON logit/logprob dump")
    ap.add_argument("--ref-bf16-bin", default=None, help="Headerless raw LE BF16 [N x V] reference logits binary")
    ap.add_argument("--cand-bf16-bin", default=None, help="Headerless raw LE BF16 [N x V] candidate logits binary")
    ap.add_argument("--passage-json", default=None, help="Passage JSON with token ids (for BF16 teacher-forced PPL)")
    ap.add_argument("--passage-name", default=None, help="Optional passage key inside --passage-json")
    ap.add_argument("--vocab-size", type=int, default=None, help="Vocab width V for BF16 binary dumps (default: infer or 248320)")
    ap.add_argument("--begin", type=int, default=0, help="Start token index for BF16 binary evaluation (default: 0)")
    ap.add_argument("--end", type=int, default=None, help="Exclusive end token index for BF16 binary evaluation")
    ap.add_argument("--metrics-json", default=None, help="Precomputed fidelity metrics JSON (or '-' for stdin)")
    ap.add_argument("--ref-url", default=None, help="Live reference server base URL")
    ap.add_argument("--cand-url", default=None, help="Live candidate server base URL")
    ap.add_argument("--ref-model", default="default", help="Model id for --ref-url")
    ap.add_argument("--cand-model", default="default", help="Model id for --cand-url")
    ap.add_argument("--endpoint-mode", choices=("auto", "openai", "llamacpp"), default="auto")
    ap.add_argument("--prompts-file", default=None, help="Prompts file (.txt, .json, or .jsonl) for live mode")
    ap.add_argument("--prompt", action="append", default=None, help="Inline prompt (repeatable) for live mode")
    ap.add_argument("--max-tokens", type=int, default=32, help="Tokens per prompt in live mode")
    ap.add_argument("--top-k", type=int, default=20, help="Top-K logprobs per token in live mode")
    ap.add_argument("--quant-tier", default=None, help="Override quant_tier label (e.g. IQ3_S, IQ4_XS)")
    ap.add_argument("--quant-bpw", type=float, default=None, help="Override quant_bpw (bits per weight)")
    ap.add_argument("--gate-track", default=None, help="Enforce frontier.TRACKS[track] fidelity caps")
    ap.add_argument("--merge-ledger", default=None, help="Merge fidelity metrics into a bench ledger JSONL file")
    ap.add_argument("--ledger-name", default=None, help="Run 'name' inside --merge-ledger to update")
    ap.add_argument("--export-frontier", default=None, help="Optional FRONTIER.jsonl path to export merged run")
    ap.add_argument("--track", default=None, help="Frontier track for --export-frontier (defaults to --gate-track)")
    ap.add_argument("--commit", default="local", help="Git commit SHA when --export-frontier is set")
    ap.add_argument("--frontier-status", choices=("baseline", "accepted", "rejected"), default="accepted")
    ap.add_argument("--notes", default="")
    ap.add_argument("--out", default=None, help="Optional JSON file path to write fidelity report")

    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()

    ref_meta: dict[str, Any] = {}
    cand_meta: dict[str, Any] = {}
    metrics: dict[str, Any]
    if args.metrics_json:
        eff_tier = args.quant_tier
        if args.gate_track and not eff_tier:
            import frontier  # noqa: E402

            spec = frontier.TRACKS.get(args.gate_track)
            if spec:
                eff_tier = spec.get("quant_tier")
        metrics = load_precomputed_metrics(
            args.metrics_json,
            quant_tier=args.quant_tier,
            quant_bpw=args.quant_bpw,
        )
        if not metrics.get("quant_tier") and eff_tier:
            metrics["quant_tier"] = eff_tier
    elif args.ref_bf16_bin and args.cand_bf16_bin:
        passage_ids: list[int] | None = None
        passage_name: str | None = args.passage_name
        if args.passage_json:
            passage_name, passage_ids = load_passage_ids(Path(args.passage_json), args.passage_name)
        eff_tier = args.quant_tier
        if args.gate_track and not eff_tier:
            import frontier  # noqa: E402

            spec = frontier.TRACKS.get(args.gate_track)
            if spec:
                eff_tier = spec.get("quant_tier")
        metrics = compute_bf16_bin_fidelity(
            Path(args.ref_bf16_bin),
            Path(args.cand_bf16_bin),
            passage_ids=passage_ids,
            vocab_size=args.vocab_size,
            begin=args.begin,
            end=args.end,
            quant_tier=eff_tier,
            quant_bpw=args.quant_bpw,
            passage_name=passage_name,
        )
    elif args.ref_logits and args.cand_logits:
        ref_steps, ref_meta = load_logit_dump(Path(args.ref_logits))
        cand_steps, cand_meta = load_logit_dump(Path(args.cand_logits))
        eff_tier = args.quant_tier or cand_meta.get("quant_tier") or ref_meta.get("quant_tier")
        eff_bpw = args.quant_bpw if args.quant_bpw is not None else cand_meta.get("quant_bpw")
        if args.gate_track and not eff_tier:
            import frontier  # noqa: E402

            spec = frontier.TRACKS.get(args.gate_track)
            if spec:
                eff_tier = spec.get("quant_tier")
        metrics = compute_fidelity_metrics(ref_steps, cand_steps, quant_tier=eff_tier, quant_bpw=eff_bpw)
    elif args.ref_url and args.cand_url:
        prompts = _load_prompts(args.prompts_file, args.prompt)
        ref_steps = fetch_endpoint_steps(
            args.ref_url,
            prompts,
            model=args.ref_model,
            max_tokens=args.max_tokens,
            top_k=args.top_k,
            endpoint_mode=args.endpoint_mode,
        )
        cand_steps = fetch_endpoint_steps(
            args.cand_url,
            prompts,
            model=args.cand_model,
            max_tokens=args.max_tokens,
            top_k=args.top_k,
            endpoint_mode=args.endpoint_mode,
        )
        eff_tier = args.quant_tier
        if args.gate_track and not eff_tier:
            import frontier  # noqa: E402

            spec = frontier.TRACKS.get(args.gate_track)
            if spec:
                eff_tier = spec.get("quant_tier")
        metrics = compute_fidelity_metrics(ref_steps, cand_steps, quant_tier=eff_tier, quant_bpw=args.quant_bpw)
    else:
        print(
            "ERROR: specify (--ref-bf16-bin and --cand-bf16-bin), (--ref-logits and --cand-logits), "
            "(--ref-url and --cand-url), --metrics-json, or --self-test",
            file=sys.stderr,
        )
        return 2

    report: dict[str, Any] = dict(metrics)

    gate_ok: bool | None = None
    if args.gate_track:
        gate_res = gate_against_track(metrics, args.gate_track)
        report["gate"] = gate_res
        gate_ok = bool(gate_res["ok"])

    merged_row: dict[str, Any] | None = None
    if args.merge_ledger:
        if not args.ledger_name:
            print("ERROR: --ledger-name is required with --merge-ledger", file=sys.stderr)
            return 2
        merged_row = merge_fidelity_into_ledger(
            Path(args.merge_ledger),
            args.ledger_name,
            metrics,
            gate_ok=gate_ok,
        )

    if args.export_frontier:
        if merged_row is None:
            print("ERROR: --export-frontier requires --merge-ledger and --ledger-name", file=sys.stderr)
            return 2
        eff_track = args.track or args.gate_track or str(merged_row.get("track") or "")
        if not eff_track:
            print("ERROR: --track or --gate-track is required with --export-frontier", file=sys.stderr)
            return 2
        import bench_common  # noqa: E402

        st = args.frontier_status if (merged_row.get("ok") and gate_ok is not False) else "rejected"
        bench_common.export_to_frontier(
            merged_row,
            frontier_path=Path(args.export_frontier),
            track=eff_track,
            commit=args.commit,
            status=st,
            notes=args.notes,
            render_md=True,
        )

    out_text = json.dumps(report, indent=2)
    print(out_text)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(out_text + "\n", encoding="utf-8")

    return 0 if gate_ok is not False else 1


if __name__ == "__main__":
    raise SystemExit(main())
