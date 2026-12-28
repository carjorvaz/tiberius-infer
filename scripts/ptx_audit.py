#!/usr/bin/env python3
"""Single source of truth for Cascade Lake zero-VBMI and Turing sm_75 PTX/SMEM audits.

Zero external dependencies (Python 3.9+ stdlib only).

Modes:
  --audit-ptx FILE...       Audit compiled .ptx files (non-empty, zero sm_80+ ops, static SMEM <= 17,920 B,
                            and .extern .shared dynamic-SMEM detection + optional budget enforcement).
  --audit-spills FILE...    Compile production .ptx files via `ptxas -O3 -arch=sm_75 -v` in parallel and fail on any spill.
  --audit-sass-ur FILE...   Compile .ptx -> .cubin and run `cuobjdump -sass` to report per-kernel R/UR usage and uniform %.
  --audit-vbmi BIN...       Audit compiled x86_64 binaries in parallel via `objdump -d` for banned VBMI/VBMI2 opcodes.
  --audit-sources [ROOT]    Audit Rust + CUDA sources for static/dynamic SMEM launch expressions > 17,920 B.
  --self-test               Run built-in self-tests covering all static/dynamic SMEM, PTX, spill/UR, and VBMI rules.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SMEM_CAP_BYTES = 17_920
SMEM_DYNAMIC_HW_CAP_BYTES = 49_152
SMEM_PER_SM_BYTES = 65_536
SMEM_WORST_CASE_K_COLS = 2_560

VBMI_OPCODES: Tuple[str, ...] = (
    "vpermb",
    "vpermi2b",
    "vpermt2b",
    "vpmultishiftqb",
    "vpcompressb",
    "vpexpandb",
    "vpcompressw",
    "vpexpandw",
    "vpshld",
    "vpshrd",
)
VBMI_ERE = r"(^|[[:space:]])(" + "|".join(VBMI_OPCODES) + r")([[:space:]]|$)"
VBMI_RE = re.compile(r"(?:^|\s)(" + "|".join(VBMI_OPCODES) + r")(?:\s|$)")

FORBIDDEN_VBMI_ATTR_RE = re.compile(r"#\s*\[\s*target_feature\s*\([^]]*avx512vbmi2?[^]]*\)\s*\]")
FORBIDDEN_VBMI_INTRINSIC_RE = re.compile(
    r"\b_mm(?:512|256)?_(?:maskz?_)?(?:permutex2?var_epi8|multishift_epi64_epi8|"
    r"(?:compress|expand)(?:storeu)?_epi(?:8|16)|sh[lr]d[iv]?_epi(?:16|32|64))\b"
)

FORBIDDEN_PTX_COMPILED_RE = re.compile(
    r"(?:\bm16n8k16\b|\bm16n8k32\b|cp\.async(?:\.bulk)?|\.bf16\b|\.tf32\b|\bwgmma\.)"
)
FORBIDDEN_PTX_SOURCE_RE = re.compile(
    r"(?:\bm16n8k16\b|\bm16n8k32\b|cp\.async(?:\.bulk)?|\.bf16\b|\.tf32\b|"
    r"\b(?:__)?nv_bfloat16(?:2)?\b|cuda_bf16\.h|\bwgmma\.)"
)
FORBIDDEN_MAPPED_NC_RE = re.compile(r"\bld\.global\.nc\b")

_PTX_LABEL_PREFIX_RE = re.compile(r"^\s*([A-Za-z0-9_.$]+)\s*:(.*)$")
_PTX_BAR_SYNC_RE = re.compile(r"\bbar(?:rier)?\.sync\b")
_PTX_PRED_PREFIX_RE = re.compile(r"^\s*@!?%p[A-Za-z0-9_$]+\s+")
_PTX_COND_BRA_RE = re.compile(r"^\s*@!?%p[A-Za-z0-9_$]+\s+bra(?:\.uni)?\s+([A-Za-z0-9_.$]+)\s*;")
_PTX_LD_SHARED_RE = re.compile(
    r"^\s*(?:@!?%p[A-Za-z0-9_$]+\s+)?ld((?:\.[a-z0-9]+)*)\.shared((?:\.[a-z0-9]+)*)\s+(?:\{[^}]+\}|[^,]+)\s*,\s*\[([^\]]+)\]\s*;"
)
_PTX_ST_SHARED_RE = re.compile(
    r"^\s*(?:@!?%p[A-Za-z0-9_$]+\s+)?st((?:\.[a-z0-9]+)*)\.shared((?:\.[a-z0-9]+)*)\s+\[([^\]]+)\]\s*,"
)
_PTX_MOV_SYM_RE = re.compile(
    r"^\s*(?:@!?%p[A-Za-z0-9_$]+\s+)?(?:mov|cvta\.shared|cvta\.to\.shared)(?:\.[a-z0-9]+)+\s+(%[a-zA-Z0-9_$]+)\s*,\s*([A-Za-z0-9_.$%]+)\s*;"
)
_PTX_ADD_IMM_RE = re.compile(
    r"^\s*(?:@!?%p[A-Za-z0-9_$]+\s+)?add(?:\.[a-z0-9]+)+\s+(%[a-zA-Z0-9_$]+)\s*,\s*(%[a-zA-Z0-9_$]+)\s*,\s*(-?(?:0[xX][0-9a-fA-F]+|\d+))\s*;"
)
_PTX_DST_REG_RE = re.compile(
    r"^\s*(?:@!?%p[A-Za-z0-9_$]+\s+)?[a-z][a-z0-9_.]*\s+(%[a-zA-Z0-9_$]+)\s*,"
)
_PTX_ADDR_RE = re.compile(
    r"^\s*([A-Za-z0-9_.$%]+)(?:\s*([+-])\s*(0[xX][0-9a-fA-F]+|\d+))?\s*$"
)

_PTX_TYPE_BYTES: Dict[str, int] = {
    "b8": 1,
    "u8": 1,
    "s8": 1,
    "pred": 1,
    "b16": 2,
    "u16": 2,
    "s16": 2,
    "f16": 2,
    "b32": 4,
    "u32": 4,
    "s32": 4,
    "f32": 4,
    "b64": 8,
    "u64": 8,
    "s64": 8,
    "f64": 8,
}

_PTX_ENTRY_RE = re.compile(r"(?:^|\s)\.entry\s+([A-Za-z0-9_.$]+)")
_PTX_FUNC_RE = re.compile(r"(?:^|\s)\.func(?:\s*\([^)]*\))?\s+([A-Za-z0-9_.$]+)")
_PTX_SHARED_RE = re.compile(
    r"^\s*(?:\.visible\s+)?\.shared\b(?:\s+\.align\s+\d+)?(?:\s+\.v([24]))?\s+\.([a-z0-9]+)"
    r"(?:\s+\.align\s+\d+)?\s+([A-Za-z0-9_.$]+)(?:\[(\d+)\])?\s*;"
)
_PTX_EXTERN_SHARED_RE = re.compile(
    r"^\s*(?:\.visible\s+)?\.extern\s+\.shared\b(?:\s+\.align\s+\d+)?(?:\s+\.v[24])?\s+\.[a-z0-9]+"
    r"(?:\s+\.align\s+\d+)?\s+([A-Za-z0-9_.$]+)\s*(?:\[\s*\d*\s*\])?\s*;"
)
_PTX_MANGLED_LOCAL_RE = re.compile(r"^_ZZ(\d+)([A-Za-z0-9_]+)")

_RUST_CONST_INT_RE = re.compile(
    r"\bconst\s+([A-Z][A-Z0-9_]*)\s*:\s*(?:u8|u16|u32|u64|usize|i32|i64)\s*=\s*([^;]+);"
)
_RUST_LET_ASSIGN_RE = re.compile(
    r"\blet\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*[^=]+)?=\s*([^;]+);"
)
_RUST_SET_MAX_DYN_RE = re.compile(r"\.set_max_dynamic_shared_bytes\s*\(")
_RUST_CU_FUNC_ATTR_RE = re.compile(r"CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES\s*,")
_RUST_LAUNCH_RE = re.compile(r"\.launch\s*\(")
_RUST_INT_SUFFIX_RE = re.compile(r"\b(0[xX][0-9a-fA-F_]+|[0-9][0-9_]*)(?:u8|u16|u32|u64|u128|usize|i8|i16|i32|i64|i128|isize)\b")
_RUST_AS_CAST_RE = re.compile(r"\bas\s+(?:u8|u16|u32|u64|u128|usize|i8|i16|i32|i64|i128|isize|c_int|c_uint)\b")
_CUDA_EXTERN_SHARED_RE = re.compile(r"\bextern\s+__shared__\b")

BENCH_ONLY_PTX_NAMES = frozenset({"sm75_moe_bench.ptx"})
_PTXAS_ENTRY_RE = re.compile(r"Compiling entry function '([^']+)'")
_PTXAS_FUNC_PROPS_RE = re.compile(r"Function properties for\s+(\S+)")
_PTXAS_STACK_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads"
)
_PTXAS_USED_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers\b")
_PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes\s+smem\b")
_SASS_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)")
_SASS_INST_RE = re.compile(
    r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)\b(.*)$"
)
_SASS_R_REG_RE = re.compile(r"\bR(\d+)\b")
_SASS_UR_REG_RE = re.compile(r"\bUR(\d+)\b")
_SASS_UNIFORM_OP_RE = re.compile(
    r"^U(?:LDC|MOV|IADD3|IMAD|LEA|LOP3|SHF|SHL|SHR|SETP|PLOP3|PERM|FLO|BREV|POPC|IMNMX|VOTE|SEL|S2R)\b"
)


@dataclass
class PtxasKernelStats:
    name: str
    regs: int = 0
    smem_bytes: int = 0
    stack_frame_bytes: int = 0
    spill_stores: int = 0
    spill_loads: int = 0

    @property
    def has_spill(self) -> bool:
        return self.spill_stores > 0 or self.spill_loads > 0


@dataclass
class SassUrStats:
    name: str
    r_used: int
    ur_used: int
    total_insts: int
    uniform_insts: int
    regs_ptxas: int = 0
    spill_stores: int = 0
    spill_loads: int = 0

    @property
    def uniform_inst_pct(self) -> float:
        return (100.0 * self.uniform_insts / self.total_insts) if self.total_insts > 0 else 0.0

    @property
    def occupancy_pct(self) -> float:
        regs = self.regs_ptxas if self.regs_ptxas > 0 else self.r_used
        if regs <= 0:
            return 100.0
        regs_aligned = ((regs + 7) // 8) * 8
        warps_per_smsp = min(8, 512 // max(8, regs_aligned))
        return (100.0 * (4 * warps_per_smsp)) / 32.0


@dataclass
class AuditFinding:
    rule: str
    path: str
    line: int
    message: str

    def format(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line > 0 else self.path
        return f"[{self.rule}] {loc}: {self.message}"


@dataclass
class PtxAuditReport:
    path: str
    static_smem: Dict[str, int]
    dynamic_scopes: List[str]
    dynamic_symbols: List[str]
    errors: List[str]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    @property
    def max_static_smem(self) -> int:
        return max(self.static_smem.values(), default=0)


def _strip_ptx_block_comments_preserve_lines(raw_text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        return "\n" * m.group(0).count("\n")

    return re.sub(r"/\*.*?\*/", _repl, raw_text, flags=re.DOTALL)


def _bucket_for_scope(cur_scope: Optional[str], sym: str) -> str:
    if cur_scope is not None:
        return cur_scope
    m_z = _PTX_MANGLED_LOCAL_RE.match(sym)
    if m_z:
        klen = int(m_z.group(1))
        kname = m_z.group(2)[:klen]
        return f"module:{kname}" if kname else f"module_sym:{sym}"
    return f"module_sym:{sym}"


def _entry_base_name(scope: str) -> str:
    if ":" in scope:
        return scope.split(":", 1)[1]
    return scope


def _ptx_access_width_bytes(qual_before: str, qual_after: str) -> int:
    quals = [q for q in (qual_before + qual_after).split(".") if q]
    vec = 1
    elem = 4
    for q in quals:
        if q == "v2":
            vec = 2
        elif q == "v4":
            vec = 4
        elif q in _PTX_TYPE_BYTES:
            elem = _PTX_TYPE_BYTES[q]
    return vec * elem


def _resolve_static_shared_addr(
    addr_expr: str,
    static_syms: Set[str],
    reg_aliases: Dict[str, Tuple[str, int]],
) -> Optional[Tuple[str, int]]:
    m = _PTX_ADDR_RE.match(addr_expr)
    if not m:
        return None
    base = m.group(1)
    sign = m.group(2)
    imm_raw = m.group(3)
    delta = int(imm_raw, 0) if imm_raw is not None else 0
    if sign == "-":
        delta = -delta
    if base.startswith("%"):
        alias = reg_aliases.get(base)
        if alias is None:
            return None
        return alias[0], alias[1] + delta
    if base in static_syms:
        return base, delta
    return None


def _audit_entry_broadcast_war_races(
    ptx_name: str,
    scope: str,
    body_lines: Sequence[str],
    static_syms: Set[str],
) -> List[str]:
    if not static_syms:
        return []

    parsed: List[Tuple[Optional[str], str]] = []
    label_idx: Dict[str, int] = {}
    bar_indices: List[int] = []
    for idx, raw in enumerate(body_lines):
        lbl: Optional[str] = None
        stmt = raw.strip()
        m_lbl = _PTX_LABEL_PREFIX_RE.match(stmt)
        if m_lbl:
            lbl = m_lbl.group(1)
            label_idx[lbl] = idx
            stmt = m_lbl.group(2).strip()
        parsed.append((lbl, stmt))
        if stmt and _PTX_BAR_SYNC_RE.search(stmt):
            bar_indices.append(idx)

    bar_ptr = 0
    reg_aliases: Dict[str, Tuple[str, int]] = {}
    broadcast_reads: Dict[str, List[Tuple[int, int, str]]] = {}
    active_skip_targets: Set[str] = set()
    reported: Set[Tuple[str, int]] = set()
    findings: List[str] = []

    for idx, (lbl, stmt) in enumerate(parsed):
        if lbl is not None:
            active_skip_targets.discard(lbl)
        while bar_ptr < len(bar_indices) and bar_indices[bar_ptr] <= idx:
            bar_ptr += 1
        next_bar = bar_indices[bar_ptr] if bar_ptr < len(bar_indices) else len(parsed)

        if not stmt:
            continue
        if _PTX_BAR_SYNC_RE.search(stmt):
            broadcast_reads.clear()
            active_skip_targets.clear()
            reported.clear()
            continue

        m_bra = _PTX_COND_BRA_RE.match(stmt)
        if m_bra:
            target = m_bra.group(1)
            t_idx = label_idx.get(target)
            if t_idx is not None and idx < t_idx < next_bar:
                active_skip_targets.add(target)
            continue

        m_mov = _PTX_MOV_SYM_RE.match(stmt)
        if m_mov:
            dst, src = m_mov.group(1), m_mov.group(2)
            if src in static_syms:
                reg_aliases[dst] = (src, 0)
            elif src.startswith("%") and src in reg_aliases:
                reg_aliases[dst] = reg_aliases[src]
            else:
                reg_aliases.pop(dst, None)
            continue

        m_add = _PTX_ADD_IMM_RE.match(stmt)
        if m_add:
            dst, src, imm_s = m_add.group(1), m_add.group(2), m_add.group(3)
            if src in reg_aliases:
                sym, off = reg_aliases[src]
                reg_aliases[dst] = (sym, off + int(imm_s, 0))
            else:
                reg_aliases.pop(dst, None)
            continue

        m_ld = _PTX_LD_SHARED_RE.match(stmt)
        if m_ld:
            is_pred = _PTX_PRED_PREFIX_RE.match(stmt) is not None
            resolved = _resolve_static_shared_addr(m_ld.group(3), static_syms, reg_aliases)
            if resolved is not None and not is_pred and not active_skip_targets:
                sym, off = resolved
                width = _ptx_access_width_bytes(m_ld.group(1), m_ld.group(2))
                broadcast_reads.setdefault(sym, []).append((off, off + width, stmt))
            for dst_r in re.findall(r"%[a-zA-Z0-9_$]+", stmt.split("[", 1)[0]):
                reg_aliases.pop(dst_r, None)
            continue

        m_st = _PTX_ST_SHARED_RE.match(stmt)
        if m_st:
            is_pred = _PTX_PRED_PREFIX_RE.match(stmt) is not None
            is_conditional = is_pred or bool(active_skip_targets)
            resolved = _resolve_static_shared_addr(m_st.group(3), static_syms, reg_aliases)
            if is_conditional and resolved is not None:
                sym, off = resolved
                width = _ptx_access_width_bytes(m_st.group(1), m_st.group(2))
                w_end = off + width
                for r_start, r_end, r_stmt in broadcast_reads.get(sym, ()):
                    if r_start < w_end and off < r_end:
                        key = (sym, off)
                        if key not in reported:
                            reported.add(key)
                            findings.append(
                                f"{ptx_name} scope {scope}: broadcast-WAR hazard on static `.shared` "
                                f"`{sym}+{off}` in same bar.sync epoch (broadcast `{r_stmt}` followed by "
                                f"conditional `{stmt}`)"
                            )
                        break
            continue

        m_dst = _PTX_DST_REG_RE.match(stmt)
        if m_dst:
            reg_aliases.pop(m_dst.group(1), None)

    return findings


def audit_ptx_file(
    ptx_path: Path,
    cap: int = SMEM_CAP_BYTES,
    dynamic_budgets: Optional[Dict[str, int]] = None,
) -> PtxAuditReport:
    errors: List[str] = []
    if not ptx_path.is_file():
        return PtxAuditReport(str(ptx_path), {}, [], [], [f"missing PTX file: {ptx_path}"])
    if ptx_path.stat().st_size == 0:
        return PtxAuditReport(str(ptx_path), {}, [], [], [f"empty PTX file: {ptx_path}"])

    raw_text = ptx_path.read_text(encoding="utf-8", errors="replace")
    text = _strip_ptx_block_comments_preserve_lines(raw_text)

    totals: Dict[str, int] = {}
    dynamic_scopes: Set[str] = set()
    module_extern_syms: Set[str] = set()
    all_extern_syms: Set[str] = set()
    scope_static_syms: Dict[str, Set[str]] = {}
    module_static_syms: Set[str] = set()
    entry_bodies: Dict[str, List[str]] = {}

    pending_scope: Optional[str] = None
    cur_scope: Optional[str] = None
    brace_depth = 0
    bad_ptx_hits = 0

    for lno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("//", 1)[0]
        m_ban = FORBIDDEN_PTX_COMPILED_RE.search(line)
        if m_ban:
            bad_ptx_hits += 1
            if bad_ptx_hits <= 10:
                errors.append(
                    f"{ptx_path.name}:{lno}: forbidden sm_80+ PTX opcode `{m_ban.group(0)}`: {line.strip()}"
                )

        if brace_depth == 0:
            m_e = _PTX_ENTRY_RE.search(line)
            if m_e:
                pending_scope = f"entry:{m_e.group(1)}"
            else:
                m_f = _PTX_FUNC_RE.search(line)
                if m_f:
                    pending_scope = f"func:{m_f.group(1)}"

        m_ext = _PTX_EXTERN_SHARED_RE.match(line)
        if m_ext:
            sym = m_ext.group(1)
            all_extern_syms.add(sym)
            if cur_scope is not None:
                dynamic_scopes.add(cur_scope)
            else:
                module_extern_syms.add(sym)
        elif ".extern" not in line:
            m_s = _PTX_SHARED_RE.match(line)
            if m_s:
                vec = int(m_s.group(1) or "1")
                tb = _PTX_TYPE_BYTES.get(m_s.group(2), 4)
                sym = m_s.group(3)
                count = int(m_s.group(4) or "1")
                nbytes = vec * tb * count
                bucket = _bucket_for_scope(cur_scope, sym)
                totals[bucket] = totals.get(bucket, 0) + nbytes
                if cur_scope is not None:
                    scope_static_syms.setdefault(cur_scope, set()).add(sym)
                else:
                    module_static_syms.add(sym)

        opens = line.count("{")
        closes = line.count("}")
        if brace_depth == 0 and opens > 0 and pending_scope is not None:
            cur_scope = pending_scope
            totals.setdefault(cur_scope, 0)
            entry_bodies.setdefault(cur_scope, [])
            pending_scope = None
        if cur_scope is not None:
            entry_bodies.setdefault(cur_scope, []).append(line)
        brace_depth = max(0, brace_depth + opens - closes)
        if brace_depth == 0:
            cur_scope = None
            if ";" in line and opens == 0:
                pending_scope = None

    if bad_ptx_hits > 10:
        errors.append(f"{ptx_path.name}: ... and {bad_ptx_hits - 10} more forbidden sm_80+ PTX hits")

    if module_extern_syms:
        ext_sym_re = re.compile(
            r"(?<![A-Za-z0-9_.$])(" + "|".join(re.escape(s) for s in sorted(module_extern_syms)) + r")(?![A-Za-z0-9_.$])"
        )
        for scope, body_lines in entry_bodies.items():
            if scope.startswith("entry:") and ext_sym_re.search("\n".join(body_lines)):
                dynamic_scopes.add(scope)

    for scope, nbytes in sorted(totals.items()):
        if nbytes > cap:
            errors.append(f"{ptx_path.name} scope {scope} static SMEM {nbytes} B > {cap} B cap")

    if dynamic_budgets:
        for scope in sorted(dynamic_scopes):
            kname = _entry_base_name(scope)
            dyn = dynamic_budgets.get(kname, dynamic_budgets.get(scope))
            if dyn is not None:
                static_b = totals.get(scope, 0)
                total_b = static_b + dyn
                if total_b > cap:
                    errors.append(
                        f"{ptx_path.name} scope {scope} static({static_b} B) + dynamic({dyn} B) = {total_b} B > {cap} B cap"
                    )

    for scope, body_lines in sorted(entry_bodies.items()):
        if not scope.startswith("entry:"):
            continue
        static_syms = scope_static_syms.get(scope, set()) | module_static_syms
        errors.extend(_audit_entry_broadcast_war_races(ptx_path.name, scope, body_lines, static_syms))
        if "from_mapped" not in _entry_base_name(scope):
            continue
        nc_hits = [ln.strip() for ln in body_lines if FORBIDDEN_MAPPED_NC_RE.search(ln)]
        if nc_hits:
            errors.append(
                f"{ptx_path.name} scope {scope}: forbidden non-coherent `ld.global.nc` in mapped-pinned reader "
                f"({len(nc_hits)} hit(s), first: `{nc_hits[0]}`)"
            )

    return PtxAuditReport(
        path=str(ptx_path),
        static_smem=totals,
        dynamic_scopes=sorted(dynamic_scopes),
        dynamic_symbols=sorted(all_extern_syms),
        errors=errors,
    )


def _extract_balanced_delims(
    text: str,
    open_end: int,
    open_ch: str,
    close_ch: str,
) -> Optional[Tuple[str, int]]:
    n = len(text)
    depth = 1
    i = open_end
    while i < n and depth > 0:
        ch = text[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[open_end : i - 1], i


def _extract_balanced_call(text: str, open_paren_end: int) -> Optional[Tuple[str, int]]:
    return _extract_balanced_delims(text, open_paren_end, "(", ")")


def _extract_match_arm_exprs(match_body: str, tuple_idx: Optional[int]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for arm in _split_top_level_args(match_body):
        depth = 0
        arrow_pos = -1
        i = 0
        while i + 1 < len(arm):
            ch = arm[i]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif depth == 0 and arm[i : i + 2] == "=>":
                arrow_pos = i
                break
            i += 1
        if arrow_pos < 0:
            continue
        pat = " ".join(arm[:arrow_pos].split())
        rhs = arm[arrow_pos + 2 :].strip()
        if not rhs or rhs.startswith("return") or rhs.startswith("continue") or rhs.startswith("break"):
            continue
        if tuple_idx is None:
            out.append((pat, rhs))
            continue
        if rhs.startswith("(") and rhs.endswith(")"):
            elems = _split_top_level_args(rhs[1:-1])
            if 0 <= tuple_idx < len(elems):
                out.append((pat, elems[tuple_idx].strip()))
    return out


def _split_top_level_args(body: str) -> List[str]:
    args: List[str] = []
    cur = 0
    depth = 0
    for idx, ch in enumerate(body):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            args.append(body[cur:idx].strip())
            cur = idx + 1
    tail = body[cur:].strip()
    if tail:
        args.append(tail)
    return args


def _normalize_rust_int_expr(expr: str) -> str:
    s = " ".join(expr.split())
    s = _RUST_AS_CAST_RE.sub("", s)
    s = _RUST_INT_SUFFIX_RE.sub(r"\1", s)
    return s.strip()


def _eval_int_ast(
    node: ast.AST,
    env: Dict[str, int],
    *,
    unknown_as_one: bool = False,
) -> Optional[int]:
    if isinstance(node, ast.Expression):
        return _eval_int_ast(node.body, env, unknown_as_one=unknown_as_one)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if unknown_as_one:
            return 1
        return None
    if isinstance(node, ast.UnaryOp):
        val = _eval_int_ast(node.operand, env, unknown_as_one=unknown_as_one)
        if val is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return val
        if isinstance(node.op, ast.USub):
            return -val
        return None
    if isinstance(node, ast.BinOp):
        left = _eval_int_ast(node.left, env, unknown_as_one=unknown_as_one)
        right = _eval_int_ast(node.right, env, unknown_as_one=unknown_as_one)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            if unknown_as_one:
                return None
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, (ast.Div, ast.FloorDiv)):
            if right == 0:
                return None
            if unknown_as_one and not _is_const_subtree(node.right, env):
                return None
            return left // right
        if isinstance(node.op, ast.LShift):
            if right < 0 or right > 30:
                return None
            return left << right
        if isinstance(node.op, ast.RShift):
            if right < 0 or right > 64:
                return None
            if unknown_as_one and not _is_const_subtree(node.right, env):
                return None
            return left >> right
        if isinstance(node.op, ast.Mod):
            if unknown_as_one or right == 0:
                return None
            return left % right
        return None
    return None


def _is_const_subtree(node: ast.AST, env: Dict[str, int]) -> bool:
    return _eval_int_ast(node, env, unknown_as_one=False) is not None


def _eval_rust_const_int(expr: str, env: Dict[str, int]) -> Optional[int]:
    norm = _normalize_rust_int_expr(expr)
    if not norm:
        return None
    try:
        tree = ast.parse(norm, mode="eval")
    except SyntaxError:
        return None
    return _eval_int_ast(tree, env, unknown_as_one=False)


def _eval_rust_lower_bound_int(expr: str, env: Dict[str, int]) -> Optional[int]:
    """Evaluate a conservative positive lower bound assuming unknown runtime variables >= 1."""
    norm = _normalize_rust_int_expr(expr)
    if not norm:
        return None
    try:
        tree = ast.parse(norm, mode="eval")
    except SyntaxError:
        return None
    # Only apply lower-bound analysis when expression is pure arithmetic over ints and simple names.
    for sub in ast.walk(tree):
        if isinstance(sub, (ast.Call, ast.Attribute, ast.Subscript, ast.IfExp)):
            return None
        if isinstance(sub, ast.BinOp) and not isinstance(sub.op, (ast.Add, ast.Mult, ast.LShift)):
            if not _is_const_subtree(sub, env):
                return None
    val = _eval_int_ast(tree, env, unknown_as_one=True)
    if val is None or val <= 0:
        return None
    return val


def _collect_const_ints(code_only: str, initial: Optional[Dict[str, int]] = None) -> Dict[str, int]:
    env: Dict[str, int] = dict(initial or {})
    raw_defs: List[Tuple[str, str]] = []
    for m in _RUST_CONST_INT_RE.finditer(code_only):
        raw_defs.append((m.group(1), m.group(2).strip()))
    for _ in range(4):
        changed = False
        for name, rhs in raw_defs:
            if name in env:
                continue
            val = _eval_rust_const_int(rhs, env)
            if val is not None:
                env[name] = val
                changed = True
        if not changed:
            break
    return env


def _resolve_local_var_rhs(code_only: str, pos: int, var_name: str) -> Optional[str]:
    window_start = max(0, pos - 4000)
    prefix = code_only[window_start:pos]
    last_rhs: Optional[str] = None
    pat = re.compile(
        r"\blet\s+(?:mut\s+)?" + re.escape(var_name) + r"\s*(?::\s*[^=]+)?=\s*([^;]+);"
    )
    for m in pat.finditer(prefix):
        last_rhs = m.group(1).strip()
    return last_rhs


def _resolve_local_var_candidates(
    code_only: str,
    pos: int,
    var_name: str,
) -> List[Tuple[str, str]]:
    window_start = max(0, pos - 4000)
    prefix = code_only[window_start:pos]
    best_pos = -1
    best_candidates: List[Tuple[str, str]] = []

    simple_pat = re.compile(
        r"\blet\s+(?:mut\s+)?" + re.escape(var_name) + r"\s*(?::\s*[^=]+)?=\s*"
    )
    for m in simple_pat.finditer(prefix):
        tail = prefix[m.end() :]
        m_match = re.match(r"match\b[^{]*\{", tail, re.DOTALL)
        if m_match:
            ext = _extract_balanced_delims(prefix, m.end() + m_match.end(), "{", "}")
            if ext and m.start() >= best_pos:
                arms = _extract_match_arm_exprs(ext[0], None)
                if arms:
                    best_pos = m.start()
                    best_candidates = arms
            continue
        semi = tail.find(";")
        if semi >= 0 and m.start() >= best_pos:
            best_pos = m.start()
            best_candidates = [("", tail[:semi].strip())]

    tuple_pat = re.compile(r"\blet\s*\(([^)]+)\)\s*(?::\s*[^=]+)?=\s*match\b[^{]*\{", re.DOTALL)
    for m in tuple_pat.finditer(prefix):
        raw_names = [p.strip().removeprefix("mut ").strip() for p in m.group(1).split(",")]
        if var_name not in raw_names:
            continue
        tuple_idx = raw_names.index(var_name)
        ext = _extract_balanced_delims(prefix, m.end(), "{", "}")
        if ext and m.start() >= best_pos:
            arms = _extract_match_arm_exprs(ext[0], tuple_idx)
            if arms:
                best_pos = m.start()
                best_candidates = arms

    return best_candidates


def _eval_dynamic_smem_expr(
    expr: str,
    env: Dict[str, int],
) -> Tuple[Optional[int], Optional[str]]:
    val = _eval_rust_const_int(expr, env)
    if val is not None:
        return val, None
    norm = _normalize_rust_int_expr(expr)
    if re.search(r"\bk_cols\b", norm):
        worst_env = dict(env)
        worst_env["k_cols"] = SMEM_WORST_CASE_K_COLS
        worst_val = _eval_rust_const_int(norm, worst_env)
        if worst_val is not None:
            return worst_val, f"worst-case k_cols={SMEM_WORST_CASE_K_COLS}"
    lb = _eval_rust_lower_bound_int(norm, env)
    if lb is not None:
        return lb, "lower bound"
    return None, None


def audit_rust_code_smem(
    rel: str,
    code_only: str,
    crate_consts: Optional[Dict[str, int]] = None,
    cap: int = SMEM_CAP_BYTES,
    *,
    env_is_complete: bool = False,
) -> List[AuditFinding]:
    """Audit one lexed Rust file (`code_only`) for static & dynamic SMEM cap violations."""
    has_smem_const = "SMEM" in code_only and "const " in code_only
    has_set_max = "set_max_dynamic_shared_bytes" in code_only
    has_cu_attr = "CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES" in code_only
    has_launch = ".launch" in code_only
    if not (has_smem_const or has_set_max or has_cu_attr or has_launch):
        return []

    findings: List[AuditFinding] = []
    env = crate_consts if (env_is_complete and crate_consts is not None) else _collect_const_ints(code_only, crate_consts)

    # 1. All `const *SMEM*` integer constants (literal or computed expressions)
    if has_smem_const:
        for m in _RUST_CONST_INT_RE.finditer(code_only):
            cname = m.group(1)
            if "SMEM" not in cname or "PER_SM" in cname:
                continue
            rhs = m.group(2).strip()
            val = _eval_rust_const_int(rhs, env)
            if val is not None and val > cap:
                lno = code_only.count("\n", 0, m.start()) + 1
                findings.append(
                    AuditFinding(
                        "TS-L06",
                        rel,
                        lno,
                        f"per-CTA SMEM constant `{cname} = {val}` exceeds Turing sm_75 cap ({cap} B)",
                    )
                )

    # 2. `set_max_dynamic_shared_bytes(expr)` calls
    if has_set_max:
        for m in _RUST_SET_MAX_DYN_RE.finditer(code_only):
            ext = _extract_balanced_call(code_only, m.end())
            if not ext:
                continue
            body, _ = ext
            args = _split_top_level_args(body)
            if not args:
                continue
            expr = args[0]
            val = _eval_rust_const_int(expr, env)
            if val is None and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", _normalize_rust_int_expr(expr)):
                rhs = _resolve_local_var_rhs(code_only, m.start(), _normalize_rust_int_expr(expr))
                if rhs is not None:
                    val = _eval_rust_const_int(rhs, env)
            if val is not None and val > cap:
                lno = code_only.count("\n", 0, m.start()) + 1
                findings.append(
                    AuditFinding(
                        "TS-L06",
                        rel,
                        lno,
                        f"`set_max_dynamic_shared_bytes({expr})` resolves to {val} B > Turing sm_75 cap ({cap} B)",
                    )
                )

    # 3. Raw `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, expr` calls
    if has_cu_attr:
        for m in _RUST_CU_FUNC_ATTR_RE.finditer(code_only):
            tail = code_only[m.end() : m.end() + 160]
            m_val = re.match(r"\s*([^,)]+)", tail)
            if not m_val:
                continue
            expr = m_val.group(1).strip()
            val = _eval_rust_const_int(expr, env)
            if val is not None and val > cap:
                lno = code_only.count("\n", 0, m.start()) + 1
                findings.append(
                    AuditFinding(
                        "TS-L06",
                        rel,
                        lno,
                        f"CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES `{expr}` = {val} B > Turing sm_75 cap ({cap} B)",
                    )
                )

    # 4. `.launch(grid, block, smem_expr, stream, params)` dynamic SMEM launch args
    if has_launch:
        for m in _RUST_LAUNCH_RE.finditer(code_only):
            ext = _extract_balanced_call(code_only, m.end())
            if not ext:
                continue
            body, _ = ext
            args = _split_top_level_args(body)
            if len(args) < 4:
                continue
            smem_expr = args[2]
            norm = _normalize_rust_int_expr(smem_expr)
            if not norm or norm == "0":
                continue

            resolved = _eval_rust_const_int(norm, env)
            if resolved is not None:
                if resolved > cap:
                    lno = code_only.count("\n", 0, m.start()) + 1
                    findings.append(
                        AuditFinding(
                            "TS-L06",
                            rel,
                            lno,
                            f"dynamic SMEM launch `{smem_expr}` = {resolved} B > Turing sm_75 cap ({cap} B)",
                        )
                    )
                continue

            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", norm):
                candidates = _resolve_local_var_candidates(code_only, m.start(), norm)
                for arm_label, rhs in candidates:
                    cand_val, qual = _eval_dynamic_smem_expr(rhs, env)
                    if cand_val is not None and cand_val > cap:
                        lno = code_only.count("\n", 0, m.start()) + 1
                        arm_note = f" [{arm_label}]" if arm_label else ""
                        qual_note = f" ({qual})" if qual else ""
                        findings.append(
                            AuditFinding(
                                "TS-L06",
                                rel,
                                lno,
                                f"dynamic SMEM launch `{smem_expr}{arm_note} (= {rhs})`{qual_note} = {cand_val} B > Turing sm_75 cap ({cap} B)",
                            )
                        )
                continue

            dyn_val, qual = _eval_dynamic_smem_expr(norm, env)
            if dyn_val is not None and dyn_val > cap:
                lno = code_only.count("\n", 0, m.start()) + 1
                qual_note = f" ({qual})" if qual else ""
                findings.append(
                    AuditFinding(
                        "TS-L06",
                        rel,
                        lno,
                        f"dynamic SMEM launch `{smem_expr}`{qual_note} = {dyn_val} B > Turing sm_75 cap ({cap} B)",
                    )
                )

    return findings


def _strip_rust_comments_and_strings_simple(text: str) -> str:
    """Fast lightweight blanker used when ptx_audit.py runs standalone without tiger_check."""
    out: List[str] = []
    pat = re.compile(
        r'//[^\n]*'
        r'|/\*.*?\*/'
        r'|r(#*)"[\s\S]*?"\1'
        r'|"(?:\\.|[^"\\])*"',
        re.DOTALL,
    )
    pos = 0
    for m in pat.finditer(text):
        out.append(text[pos : m.start()])
        seg = m.group(0)
        out.append("\n" * seg.count("\n") + " " * (len(seg) - seg.count("\n")))
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def audit_sources(root: Path, cap: int = SMEM_CAP_BYTES) -> Tuple[List[AuditFinding], Dict[str, Any]]:
    """Audit all Rust + CUDA sources under `root/crates` for static & dynamic SMEM compliance."""
    root = root.resolve()
    crates_dir = root / "crates"
    findings: List[AuditFinding] = []
    extern_shared_kernels: List[Dict[str, Any]] = []

    if not crates_dir.is_dir():
        return findings, {"extern_shared_sites": 0, "kernels": []}

    # Collect per-crate integer constants first so cross-module SMEM constants resolve accurately.
    crate_rs_files: Dict[str, List[Tuple[str, str]]] = {}
    crate_consts: Dict[str, Dict[str, int]] = {}
    for rs_path in sorted(crates_dir.rglob("*.rs")):
        parts = rs_path.relative_to(crates_dir).parts
        cname = parts[0] if parts else ""
        rel = rs_path.relative_to(root).as_posix()
        raw = rs_path.read_text(encoding="utf-8", errors="replace")
        code_only = _strip_rust_comments_and_strings_simple(raw)
        crate_rs_files.setdefault(cname, []).append((rel, code_only))

    for cname, files in crate_rs_files.items():
        merged = "\n".join(code for _, code in files)
        crate_consts[cname] = _collect_const_ints(merged)
        for rel, code_only in files:
            findings.extend(audit_rust_code_smem(rel, code_only, crate_consts[cname], cap=cap))

    for cu_path in sorted(crates_dir.rglob("*.cu")) + sorted(crates_dir.rglob("*.cuh")):
        rel = cu_path.relative_to(root).as_posix()
        raw = cu_path.read_text(encoding="utf-8", errors="replace")
        lines = raw.splitlines()
        for lno, line in enumerate(lines, 1):
            if _CUDA_EXTERN_SHARED_RE.search(line):
                extern_shared_kernels.append({"path": rel, "line": lno, "decl": line.strip()})

    return findings, {
        "extern_shared_sites": len(extern_shared_kernels),
        "kernels": extern_shared_kernels,
    }


def _audit_one_vbmi_binary(bin_path: Path) -> Tuple[str, List[str], Optional[str]]:
    if not bin_path.is_file() or not os.access(bin_path, os.X_OK):
        return str(bin_path), [], f"missing or non-executable binary: {bin_path}"
    proc = subprocess.Popen(
        ["objdump", "-d", str(bin_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    hits: List[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        if VBMI_RE.search(line):
            if len(hits) < 10:
                hits.append(line.rstrip())
    stderr_txt = proc.stderr.read() if proc.stderr is not None else ""
    rc = proc.wait()
    if rc != 0:
        return str(bin_path), hits, f"objdump -d failed (rc={rc}) on {bin_path}: {stderr_txt.strip()}"
    return str(bin_path), hits, None


def discover_workspace_binaries(root: Path) -> List[str]:
    """Return sorted exact Cargo binary names declared by workspace members under `root`."""
    ws_toml = root / "Cargo.toml"
    if not ws_toml.is_file():
        return []
    ws_text = ws_toml.read_text(encoding="utf-8")
    m = re.search(r"members\s*=\s*\[(.*?)\]", ws_text, re.DOTALL)
    members = re.findall(r'"([^"]+)"', m.group(1)) if m else []
    bins: List[str] = []
    seen: Set[str] = set()
    for rel in members:
        cdir = root / rel
        manifest = cdir / "Cargo.toml"
        if not manifest.is_file():
            continue
        txt = manifest.read_text(encoding="utf-8")
        pkg_m = re.search(r'\[package\][^\[]*?\bname\s*=\s*"([^"]+)"', txt, re.DOTALL)
        pkg_name = pkg_m.group(1) if pkg_m else cdir.name
        explicit_paths: Set[str] = set()
        for bm in re.finditer(r"\[\[bin\]\](.*?)(?=\n\[|\Z)", txt, re.DOTALL):
            blk = bm.group(1)
            nm = re.search(r'\bname\s*=\s*"([^"]+)"', blk)
            pm = re.search(r'\bpath\s*=\s*"([^"]+)"', blk)
            if nm:
                bname = nm.group(1)
                if bname not in seen:
                    seen.add(bname)
                    bins.append(bname)
            if pm:
                explicit_paths.add(pm.group(1).lstrip("./"))
        if (cdir / "src" / "main.rs").is_file() and "src/main.rs" not in explicit_paths:
            if pkg_name not in seen:
                seen.add(pkg_name)
                bins.append(pkg_name)
        bin_dir = cdir / "src" / "bin"
        if bin_dir.is_dir():
            for bf in sorted(bin_dir.glob("*.rs")):
                rel_bf = f"src/bin/{bf.name}"
                if rel_bf not in explicit_paths and bf.stem not in seen:
                    seen.add(bf.stem)
                    bins.append(bf.stem)
    return sorted(bins)


def audit_vbmi_binaries(bin_paths: Sequence[Path], jobs: Optional[int] = None) -> Tuple[bool, List[str]]:
    if not bin_paths:
        return False, ["no binaries specified for VBMI audit"]
    max_workers = jobs or max(1, min(len(bin_paths), os.cpu_count() or 4))
    errors: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_audit_one_vbmi_binary, p) for p in bin_paths]
        for fut in futs:
            bname, hits, err = fut.result()
            if err:
                errors.append(err)
            elif hits:
                errors.append(f"forbidden AVX-512 VBMI/VBMI2 opcode found in {bname}:")
                for h in hits:
                    errors.append(f"  {h}")
    return len(errors) == 0, errors


def _find_cuda_tool(tool_name: str) -> Optional[str]:
    found = shutil.which(tool_name)
    if found:
        return found
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        base = os.environ.get(env_key, "").strip()
        if base:
            cand = Path(base) / "bin" / tool_name
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


def parse_ptxas_verbose_output(stderr_text: str) -> List[PtxasKernelStats]:
    kernels: Dict[str, PtxasKernelStats] = {}
    cur_entry: Optional[str] = None
    cur_props: Optional[str] = None
    for raw in stderr_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m_entry = _PTXAS_ENTRY_RE.search(line)
        if m_entry:
            kname = m_entry.group(1)
            cur_entry = kname
            cur_props = kname
            kernels.setdefault(kname, PtxasKernelStats(name=kname))
            continue
        m_props = _PTXAS_FUNC_PROPS_RE.search(line)
        if m_props:
            fname = m_props.group(1)
            cur_props = fname
            kernels.setdefault(fname, PtxasKernelStats(name=fname))
            continue
        m_spill = _PTXAS_STACK_SPILL_RE.search(line)
        if m_spill:
            target = cur_props or cur_entry
            if target is not None:
                st = kernels.setdefault(target, PtxasKernelStats(name=target))
                st.stack_frame_bytes = max(st.stack_frame_bytes, int(m_spill.group(1)))
                st.spill_stores = max(st.spill_stores, int(m_spill.group(2)))
                st.spill_loads = max(st.spill_loads, int(m_spill.group(3)))
        m_regs = _PTXAS_USED_REGS_RE.search(line)
        if m_regs:
            target = cur_entry or cur_props
            if target is not None:
                st = kernels.setdefault(target, PtxasKernelStats(name=target))
                st.regs = max(st.regs, int(m_regs.group(1)))
                m_sm = _PTXAS_SMEM_RE.search(line)
                if m_sm:
                    st.smem_bytes = max(st.smem_bytes, int(m_sm.group(1)))
    return list(kernels.values())


def parse_cuobjdump_sass_ur(
    sass_text: str,
    ptxas_stats: Optional[Dict[str, PtxasKernelStats]] = None,
) -> List[SassUrStats]:
    stats_map = ptxas_stats or {}
    out: List[SassUrStats] = []
    cur_name: Optional[str] = None
    max_r = -1
    max_ur = -1
    total_insts = 0
    uniform_insts = 0

    def _flush() -> None:
        nonlocal cur_name, max_r, max_ur, total_insts, uniform_insts
        if cur_name is None:
            return
        ps = stats_map.get(cur_name)
        r_used = (max_r + 1) if max_r >= 0 else 0
        ur_used = (max_ur + 1) if max_ur >= 0 else 0
        out.append(
            SassUrStats(
                name=cur_name,
                r_used=r_used,
                ur_used=ur_used,
                total_insts=total_insts,
                uniform_insts=uniform_insts,
                regs_ptxas=ps.regs if ps is not None else r_used,
                spill_stores=ps.spill_stores if ps is not None else 0,
                spill_loads=ps.spill_loads if ps is not None else 0,
            )
        )
        cur_name = None
        max_r = -1
        max_ur = -1
        total_insts = 0
        uniform_insts = 0

    for raw in sass_text.splitlines():
        m_fn = _SASS_FUNC_RE.match(raw)
        if m_fn:
            _flush()
            cur_name = m_fn.group(1)
            continue
        if cur_name is None:
            continue
        m_inst = _SASS_INST_RE.match(raw)
        if not m_inst:
            continue
        op = m_inst.group(1)
        rest = m_inst.group(2)
        if op == "NOP" or op.startswith("NOP."):
            continue
        total_insts += 1
        if op.startswith("U") and (
            _SASS_UNIFORM_OP_RE.match(op) or _SASS_UR_REG_RE.search(rest) or re.search(r"\bUP\d+\b", rest)
        ):
            uniform_insts += 1
        for rm in _SASS_R_REG_RE.finditer(rest):
            idx = int(rm.group(1))
            if idx > max_r:
                max_r = idx
        for urm in _SASS_UR_REG_RE.finditer(rest):
            idx = int(urm.group(1))
            if idx > max_ur:
                max_ur = idx

    _flush()
    return out


def _compile_ptx_for_spills(
    ptx_path: Path,
    ptxas_bin: str,
    arch: str = "sm_75",
) -> Tuple[str, List[PtxasKernelStats], Optional[str]]:
    if not ptx_path.is_file():
        return str(ptx_path), [], f"missing PTX file: {ptx_path}"
    if ptx_path.stat().st_size == 0:
        return str(ptx_path), [], f"empty PTX file: {ptx_path}"
    with tempfile.TemporaryDirectory(prefix="ptx_spill_") as td:
        cubin = Path(td) / (ptx_path.stem + ".cubin")
        proc = subprocess.run(
            [ptxas_bin, "-O3", f"-arch={arch}", "-v", str(ptx_path), "-o", str(cubin)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            check=False,
        )
        combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
        if proc.returncode != 0:
            tail = " | ".join(ln.strip() for ln in combined.splitlines()[-6:] if ln.strip())
            return str(ptx_path), [], f"ptxas failed (rc={proc.returncode}) on {ptx_path.name}: {tail}"
        return str(ptx_path), parse_ptxas_verbose_output(combined), None


def audit_ptx_spills(
    ptx_paths: Sequence[Path],
    *,
    arch: str = "sm_75",
    jobs: Optional[int] = None,
    include_bench: bool = False,
) -> Tuple[bool, List[Dict[str, Any]], List[str]]:
    ptxas_bin = _find_cuda_tool("ptxas")
    if not ptxas_bin:
        return False, [], ["ptxas not found in PATH or CUDA_HOME/bin"]
    filtered: List[Path] = []
    skipped: List[str] = []
    for p in ptx_paths:
        if not include_bench and p.name in BENCH_ONLY_PTX_NAMES:
            skipped.append(p.name)
            continue
        filtered.append(p)
    if not filtered:
        return False, [], [f"no production PTX files to audit (skipped={skipped})"]
    max_workers = jobs or max(1, min(len(filtered), os.cpu_count() or 4))
    errors: List[str] = []
    reports: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_compile_ptx_for_spills, p, ptxas_bin, arch) for p in filtered]
        for fut in futs:
            pstr, kstats, err = fut.result()
            pname = Path(pstr).name
            spillers = [k for k in kstats if k.has_spill]
            if err:
                errors.append(err)
            for sp in spillers:
                errors.append(
                    f"{pname} kernel `{sp.name}` spilled: regs={sp.regs}, "
                    f"stack={sp.stack_frame_bytes} B, spill_stores={sp.spill_stores} B, "
                    f"spill_loads={sp.spill_loads} B"
                )
            reports.append(
                {
                    "path": pstr,
                    "kernels": len(kstats),
                    "spilling_kernels": [
                        {
                            "name": k.name,
                            "regs": k.regs,
                            "stack_frame_bytes": k.stack_frame_bytes,
                            "spill_stores": k.spill_stores,
                            "spill_loads": k.spill_loads,
                        }
                        for k in spillers
                    ],
                    "max_regs": max((k.regs for k in kstats), default=0),
                    "error": err,
                }
            )
    return len(errors) == 0, reports, errors


def _audit_one_sass_ur(
    ptx_path: Path,
    ptxas_bin: str,
    cuobjdump_bin: str,
    arch: str = "sm_75",
) -> Tuple[str, List[SassUrStats], Optional[str]]:
    if not ptx_path.is_file():
        return str(ptx_path), [], f"missing PTX file: {ptx_path}"
    if ptx_path.stat().st_size == 0:
        return str(ptx_path), [], f"empty PTX file: {ptx_path}"
    with tempfile.TemporaryDirectory(prefix="ptx_sass_ur_") as td:
        cubin = Path(td) / (ptx_path.stem + ".cubin")
        p_as = subprocess.run(
            [ptxas_bin, "-O3", f"-arch={arch}", "-v", str(ptx_path), "-o", str(cubin)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            check=False,
        )
        as_out = (p_as.stderr or "") + "\n" + (p_as.stdout or "")
        if p_as.returncode != 0:
            tail = " | ".join(ln.strip() for ln in as_out.splitlines()[-6:] if ln.strip())
            return str(ptx_path), [], f"ptxas failed (rc={p_as.returncode}) on {ptx_path.name}: {tail}"
        ptxas_map = {k.name: k for k in parse_ptxas_verbose_output(as_out)}
        p_dump = subprocess.run(
            [cuobjdump_bin, "-sass", str(cubin)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            check=False,
        )
        if p_dump.returncode != 0:
            return (
                str(ptx_path),
                [],
                f"cuobjdump -sass failed (rc={p_dump.returncode}) on {ptx_path.name}: {(p_dump.stderr or '').strip()}",
            )
        return str(ptx_path), parse_cuobjdump_sass_ur(p_dump.stdout or "", ptxas_map), None


def audit_ptx_sass_ur(
    ptx_paths: Sequence[Path],
    *,
    arch: str = "sm_75",
    jobs: Optional[int] = None,
    include_bench: bool = False,
) -> Tuple[bool, List[Dict[str, Any]], List[str]]:
    ptxas_bin = _find_cuda_tool("ptxas")
    cuobjdump_bin = _find_cuda_tool("cuobjdump")
    if not ptxas_bin:
        return False, [], ["ptxas not found in PATH or CUDA_HOME/bin"]
    if not cuobjdump_bin:
        return False, [], ["cuobjdump not found in PATH or CUDA_HOME/bin"]
    filtered = [p for p in ptx_paths if include_bench or p.name not in BENCH_ONLY_PTX_NAMES]
    if not filtered:
        return False, [], ["no PTX files specified for --audit-sass-ur"]
    max_workers = jobs or max(1, min(len(filtered), os.cpu_count() or 4))
    errors: List[str] = []
    reports: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_audit_one_sass_ur, p, ptxas_bin, cuobjdump_bin, arch) for p in filtered]
        for fut in futs:
            pstr, klist, err = fut.result()
            if err:
                errors.append(err)
            reports.append(
                {
                    "path": pstr,
                    "error": err,
                    "kernels": [
                        {
                            "name": k.name,
                            "r_used": k.r_used,
                            "regs_ptxas": k.regs_ptxas,
                            "ur_used": k.ur_used,
                            "uniform_inst_pct": round(k.uniform_inst_pct, 2),
                            "occupancy_pct": round(k.occupancy_pct, 2),
                            "uniform_insts": k.uniform_insts,
                            "total_insts": k.total_insts,
                            "spill_stores": k.spill_stores,
                            "spill_loads": k.spill_loads,
                        }
                        for k in klist
                    ],
                }
            )
    return len(errors) == 0, reports, errors


def run_self_test() -> int:
    # 1. VBMI regex tests
    for bad_op in VBMI_OPCODES:
        assert VBMI_RE.search(f"  401234: 62 f2 7d 48 8d c0    {bad_op} %zmm0,%zmm1,%zmm2"), bad_op
    for ok_op in ("vpdpbusd", "vpermd", "vpermq", "vpshufb", "vmovdqu64"):
        assert not VBMI_RE.search(f"  401234: 62 f2 7d 48 50 c0    {ok_op} %zmm0,%zmm1,%zmm2"), ok_op

    with tempfile.TemporaryDirectory(prefix="ptx_audit_test_") as td:
        root = Path(td)

        # 2. Clean PTX with static SMEM <= 17,920 B + dynamic .extern .shared
        clean_ptx = root / "clean.ptx"
        clean_ptx.write_text(
            ".version 7.5\n"
            ".target sm_75\n"
            ".extern .shared .align 16 .b8 g_dyn_smem[];\n"
            ".visible .entry k_static() {\n"
            "  .shared .align 16 .b8 buf[16384];\n"
            "  // .shared .b8 fake_comment[99999];\n"
            "  /* .shared .b8 block_comment[99999]; */\n"
            "  ret;\n"
            "}\n"
            ".visible .entry k_dyn() {\n"
            "  .shared .align 4 .f32 tmp[64];\n"
            "  cvta.shared.u64 %rd1, g_dyn_smem;\n"
            "  ret;\n"
            "}\n",
            encoding="utf-8",
        )
        rep = audit_ptx_file(clean_ptx)
        assert rep.ok, f"expected clean PTX to pass: {rep.errors}"
        assert rep.static_smem["entry:k_static"] == 16384
        assert rep.static_smem["entry:k_dyn"] == 256
        assert "entry:k_dyn" in rep.dynamic_scopes, rep.dynamic_scopes
        assert "entry:k_static" not in rep.dynamic_scopes, rep.dynamic_scopes

        # 3. Dynamic budget enforcement: static(256) + dynamic(17920) = 18176 > 17920 must FAIL
        rep_dyn_bad = audit_ptx_file(clean_ptx, dynamic_budgets={"k_dyn": 17_920})
        assert not rep_dyn_bad.ok, "expected static+dynamic > 17920 to fail"
        rep_dyn_ok = audit_ptx_file(clean_ptx, dynamic_budgets={"k_dyn": 17_440})
        assert rep_dyn_ok.ok, f"expected static+dynamic <= 17920 to pass: {rep_dyn_ok.errors}"

        # 4. Empty PTX must FAIL
        empty_ptx = root / "empty.ptx"
        empty_ptx.write_text("", encoding="utf-8")
        assert not audit_ptx_file(empty_ptx).ok, "expected empty PTX to fail"

        # 5. Static SMEM > 17,920 B (entry scope & mangled module scope) must FAIL
        big_ptx = root / "big.ptx"
        big_ptx.write_text(
            ".visible .entry k_big() {\n"
            "  .shared .align 16 .b8 buf[18432];\n"
            "  ret;\n"
            "}\n",
            encoding="utf-8",
        )
        assert not audit_ptx_file(big_ptx).ok, "expected >17920 static SMEM to fail"

        mangled_ptx = root / "mangled.ptx"
        mangled_ptx.write_text(
            ".shared .align 4 .f32 _ZZ4kfooE3arr[4608];\n",
            encoding="utf-8",
        )
        assert not audit_ptx_file(mangled_ptx).ok, "expected mangled module SMEM > 17920 to fail"

        # 6. Forbidden sm_80+ PTX opcodes must FAIL
        for bad_op in (
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
            "mma.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32",
            "cp.async.ca.shared.global [%r1], [%rd1], 4;",
            "cp.async.bulk.tensor.1d",
            "fma.rn.bf16 %r0, %r1, %r2, %r3;",
            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32",
            "wgmma.mma_async.sync.aligned",
        ):
            bad_ptx = root / "bad_op.ptx"
            bad_ptx.write_text(f".visible .entry k() {{\n  {bad_op}\n  ret;\n}}\n", encoding="utf-8")
            assert not audit_ptx_file(bad_ptx).ok, f"expected forbidden PTX to fail: {bad_op}"

        # 6b. Mapped-pinned reader coherence gate: zero ld.global.nc in any *from_mapped* .entry
        mapped_ok = root / "mapped_ok.ptx"
        mapped_ok.write_text(
            ".visible .entry k_add_from_mapped_and_fetch_mt() {\n"
            "  ld.volatile.global.u32 %r1, [%rd1];\n"
            "  ld.volatile.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd2];\n"
            "  ld.global.v4.f32 {%f5, %f6, %f7, %f8}, [%rd3];\n"
            "  // ld.global.nc.v4.f32 comment ignored\n"
            "  ret;\n"
            "}\n"
            ".visible .entry k_regular_vram() {\n"
            "  ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd1];\n"
            "  ret;\n"
            "}\n",
            encoding="utf-8",
        )
        rep_mapped_ok = audit_ptx_file(mapped_ok)
        assert rep_mapped_ok.ok, f"expected volatile from_mapped PTX to pass: {rep_mapped_ok.errors}"

        for kname, bad_ld in (
            ("k_add_from_mapped_and_fetch_mt", "ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd1];"),
            ("k_add_inplace_from_mapped", "ld.global.nc.f32 %f1, [%rd1];"),
        ):
            mapped_bad = root / f"{kname}.ptx"
            mapped_bad.write_text(
                f".visible .entry {kname}() {{\n  {bad_ld}\n  ret;\n}}\n",
                encoding="utf-8",
            )
            rep_mapped_bad = audit_ptx_file(mapped_bad)
            assert not rep_mapped_bad.ok, f"expected ld.global.nc in {kname} to fail"
            assert any("ld.global.nc" in e for e in rep_mapped_bad.errors), rep_mapped_bad.errors

        # 6c. Static PTX broadcast-WAR-race scanner tests (pre-Wave-F fail vs fixed disjoint-slot pass)
        war_pred_bad = root / "war_pred_bad.ptx"
        war_pred_bad.write_text(
            ".visible .entry k_pre_wavef_softmax() {\n"
            "  .shared .align 4 .f32 s_w[8];\n"
            "  bar.sync 0;\n"
            "  ld.shared.f32 %f1, [s_w];\n"
            "  add.f32 %f2, %f1, %f3;\n"
            "  @%p1 st.shared.f32 [s_w], %f2;\n"
            "  bar.sync 0;\n"
            "  ret;\n"
            "}\n",
            encoding="utf-8",
        )
        rep_war_pred = audit_ptx_file(war_pred_bad)
        assert not rep_war_pred.ok, "expected predicated broadcast-WAR on [s_w] to fail"
        assert any("broadcast-WAR" in e and "s_w+0" in e for e in rep_war_pred.errors), rep_war_pred.errors

        war_bra_bad = root / "war_bra_bad.ptx"
        war_bra_bad.write_text(
            ".visible .entry k_pre_wavef_ple() {\n"
            "  .shared .align 4 .b8 _ZZ15k_pre_wavef_pleE5s_buf[96];\n"
            "  mov.u32 %r1, _ZZ15k_pre_wavef_pleE5s_buf;\n"
            "  add.s32 %r2, %r1, 32;\n"
            "  bar.sync 0;\n"
            "  ld.shared.f32 %f1, [%r2];\n"
            "  @%p1 bra $L_skip_leader;\n"
            "  st.shared.f32 [%r1+32], %f9;\n"
            "$L_skip_leader:\n"
            "  bar.sync 0;\n"
            "  ret;\n"
            "}\n",
            encoding="utf-8",
        )
        rep_war_bra = audit_ptx_file(war_bra_bad)
        assert not rep_war_bra.ok, "expected branch-guarded aliased broadcast-WAR on s_buf+32 to fail"
        assert any("broadcast-WAR" in e and "s_buf+32" in e for e in rep_war_bra.errors), rep_war_bra.errors

        war_fixed_ok = root / "war_fixed_ok.ptx"
        war_fixed_ok.write_text(
            ".visible .entry k_post_wavef_disjoint() {\n"
            "  .shared .align 4 .f32 s_w[8];\n"
            "  .shared .align 4 .f32 s_bcast[2];\n"
            "  .shared .align 4 .u32 s_meta[4];\n"
            "  .shared .align 4 .u32 s_tot;\n"
            "  mov.u32 %r1, s_w;\n"
            "  bar.sync 0;\n"
            "  ld.shared.f32 %f1, [s_bcast];\n"
            "  ld.shared.f32 %f2, [s_bcast+4];\n"
            "  shl.b32 %r2, %r_warp, 2;\n"
            "  add.s32 %r3, %r1, %r2;\n"
            "  @%p1 st.shared.f32 [%r3], %f4;\n"
            "  @%p1 st.shared.f32 [s_w], %f5;\n"
            "  bar.sync 0;\n"
            "  ld.shared.u32 %r10, [s_meta];\n"
            "  @%p2 st.shared.u32 [s_meta+8], %r11;\n"
            "  bar.sync 0;\n"
            "  @%p3 bra $L_after_tid0;\n"
            "  ld.shared.u32 %r20, [s_tot];\n"
            "  add.u32 %r21, %r20, 1;\n"
            "  st.shared.u32 [s_tot], %r21;\n"
            "$L_after_tid0:\n"
            "  bar.sync 0;\n"
            "  ld.shared.f32 %f6, [s_bcast];\n"
            "  bar.sync 0;\n"
            "  @%p4 st.shared.f32 [s_bcast], %f7;\n"
            "  bar.sync 0;\n"
            "  ret;\n"
            "}\n",
            encoding="utf-8",
        )
        rep_war_ok = audit_ptx_file(war_fixed_ok)
        assert rep_war_ok.ok, f"expected disjoint-slot / indexed / tid0-guarded PTX to pass: {rep_war_ok.errors}"

        ptx88_ok = root / "ti_ptxgen_88.ptx"
        ptx88_ok.write_text(
            ".version 8.8\n"
            ".target sm_75\n"
            ".address_size 64\n"
            ".visible .entry k_ptxgen_demo(.param .u64 p0) {\n"
            "  .reg .u32 %r<4>;\n"
            "  .reg .u64 %rd<2>;\n"
            "  ld.param.u64 %rd0, [p0];\n"
            "  ld.acquire.gpu.global.u32 %r0, [%rd0];\n"
            "  st.release.gpu.global.u32 [%rd0], %r0;\n"
            "  atom.acq_rel.gpu.global.add.u32 %r1, [%rd0], 1;\n"
            "  bar.warp.sync 0xffffffff;\n"
            "  ret;\n"
            "}\n",
            encoding="utf-8",
        )
        rep_ptx88 = audit_ptx_file(ptx88_ok)
        assert rep_ptx88.ok, f"expected PTX 8.8 sm_75 acquire/release/warp-sync to pass: {rep_ptx88.errors}"
        occ_demo = SassUrStats(
            name="k_occ",
            r_used=64,
            ur_used=8,
            total_insts=100,
            uniform_insts=25,
            regs_ptxas=64,
        )
        assert occ_demo.occupancy_pct == 100.0, occ_demo.occupancy_pct
        occ_low = SassUrStats(
            name="k_occ_low",
            r_used=255,
            ur_used=12,
            total_insts=100,
            uniform_insts=20,
            regs_ptxas=255,
        )
        assert occ_low.occupancy_pct == 25.0, occ_low.occupancy_pct

        war_vec_bad = root / "war_vec_bad.ptx"
        war_vec_bad.write_text(
            ".visible .entry k_pre_wavef_vec() {\n"
            "  .shared .align 8 .f32 s_tmp[4];\n"
            "  bar.sync 0;\n"
            "  ld.shared.v2.f32 {%f1, %f2}, [s_tmp];\n"
            "  @%p1 st.shared.f32 [s_tmp+4], %f3;\n"
            "  bar.sync 0;\n"
            "  ret;\n"
            "}\n",
            encoding="utf-8",
        )
        rep_war_vec = audit_ptx_file(war_vec_bad)
        assert not rep_war_vec.ok, "expected v2 broadcast-WAR overlapping s_tmp+4 to fail"
        assert any("broadcast-WAR" in e and "s_tmp+4" in e for e in rep_war_vec.errors), rep_war_vec.errors

        # 7. Rust static & dynamic SMEM source audit tests
        clean_rs = (
            "pub const TILE_BYTES: u32 = 1024;\n"
            "pub const OK_SMEM_BYTES: u32 = TILE_BYTES * 17;\n"
            "pub const SHARED_MEM_PER_SM_BYTES: u32 = 65_536;\n"
            "fn ok(f: &K, s: &S, b: usize, nb: usize, blk: usize, a: &mut [u8]) {\n"
            "    let _ = f.set_max_dynamic_shared_bytes(17_920);\n"
            "    let smem = (b * 512 * 4) as u32;\n"
            "    let rep = (16 * nb * blk) as u32;\n"
            "    let _ = f.launch((1, 1, 1), (128, 1, 1), OK_SMEM_BYTES, s, a);\n"
            "    let _ = f.launch((1, 1, 1), (128, 1, 1), smem, s, a);\n"
            "    let _ = f.launch((1, 1, 1), (256, 1, 1), rep, s, a);\n"
            "}\n"
        )
        assert audit_rust_code_smem("ok.rs", clean_rs) == [], audit_rust_code_smem("ok.rs", clean_rs)

        for label, bad_rs in (
            ("literal const", "pub const BAD_SMEM_BYTES: u32 = 19_488;\n"),
            ("computed const", "pub const BAD_SMEM_BYTES: u32 = 1024 * 20;\n"),
            ("cross const", "pub const TILE: u32 = 1024;\npub const BAD_SMEM_BYTES: u32 = TILE * 18;\n"),
            ("set_max_dynamic literal", "fn f(k: &K) { let _ = k.set_max_dynamic_shared_bytes(20_480); }\n"),
            ("set_max_dynamic expr", "const B: usize = 4096;\nfn f(k: &K) { let _ = k.set_max_dynamic_shared_bytes(B * 5); }\n"),
            ("launch literal", "fn f(k: &K, s: &S, a: &mut [u8]) { let _ = k.launch((1,1,1), (128,1,1), 18_000, s, a); }\n"),
            ("launch expr", "fn f(k: &K, s: &S, a: &mut [u8]) { let _ = k.launch((1,1,1), (128,1,1), (9 * 2048) as u32, s, a); }\n"),
            ("launch local var", "fn f(k: &K, s: &S, a: &mut [u8]) { let sm = (16 * 1024 + 2048) as u32; let _ = k.launch((1,1,1), (128,1,1), sm, s, a); }\n"),
            ("launch runtime lower bound", "fn f(k: &K, s: &S, b: usize, a: &mut [u8]) { let _ = k.launch((1,1,1), (128,1,1), (b * 20_000) as u32, s, a); }\n"),
            (
                "repack tuple match IQ4_XS > cap at K=2560",
                "fn f(k: &K, ty: T, k_cols: usize, s: &S, a: &mut [u8]) {\n"
                "    let (func, tile_bytes) = match ty {\n"
                "        T::IQ3_S => (&k.a, 16 * (k_cols / 256) * 110),\n"
                "        T::IQ4_XS => (&k.b, 16 * (k_cols / 256) * 136),\n"
                "        _ => return,\n"
                "    };\n"
                "    let _ = func.launch((1,1,1), (256,1,1), tile_bytes as u32, s, a);\n"
                "}\n",
            ),
            (
                "repack tuple match IQ4_NL > cap at K=2560",
                "fn f(k: &K, ty: T, k_cols: usize, s: &S, a: &mut [u8]) {\n"
                "    let (func, tile_bytes) = match ty {\n"
                "        T::IQ4_NL => (&k.a, 16 * (k_cols / 32) * 18),\n"
                "        _ => return,\n"
                "    };\n"
                "    let _ = func.launch((1,1,1), (256,1,1), tile_bytes as u32, s, a);\n"
                "}\n",
            ),
            (
                "direct k_cols launch > cap at K=2560",
                "fn f(k: &K, k_cols: usize, s: &S, a: &mut [u8]) {\n"
                "    let _ = k.launch((1,1,1), (256,1,1), (16 * (k_cols / 256) * 136) as u32, s, a);\n"
                "}\n",
            ),
        ):
            res = audit_rust_code_smem("bad.rs", bad_rs)
            assert res, f"expected SMEM audit to catch {label}"

        ok_repack_rs = (
            "fn f(k: &K, ty: T, k_cols: usize, s: &S, a: &mut [u8]) {\n"
            "    let (func, tile_bytes) = match ty {\n"
            "        T::IQ3_S => (&k.a, 16 * (k_cols / 256) * 110),\n"
            "        T::IQ4_XS => (&k.b, 8 * (k_cols / 256) * 136),\n"
            "        T::IQ4_NL => (&k.c, 8 * (k_cols / 32) * 18),\n"
            "        T::Q2_0 => (&k.d, 16 * (k_cols / 64) * 18),\n"
            "        _ => return,\n"
            "    };\n"
            "    let _ = func.launch((1,1,1), (256,1,1), tile_bytes as u32, s, a);\n"
            "}\n"
        )
        assert audit_rust_code_smem("ok_repack.rs", ok_repack_rs) == [], audit_rust_code_smem("ok_repack.rs", ok_repack_rs)

        # 8. Workspace binary discovery test
        (root / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/ti-demo"]\n', encoding="utf-8")
        demo_src = root / "crates" / "ti-demo" / "src" / "bin"
        demo_src.mkdir(parents=True, exist_ok=True)
        (root / "crates" / "ti-demo" / "Cargo.toml").write_text(
            '[package]\nname = "ti-demo"\nversion = "0.1.0"\n'
            '[[bin]]\nname = "ti-demo-cli"\npath = "src/bin/demo_cli.rs"\n',
            encoding="utf-8",
        )
        (demo_src / "demo_cli.rs").write_text("fn main() {}\n", encoding="utf-8")
        assert discover_workspace_binaries(root) == ["ti-demo-cli"], discover_workspace_binaries(root)

        # 9. ptxas -v spill parser + cuobjdump -sass UR/R parser self-tests
        sample_ptxas = (
            "ptxas info    : 0 bytes gmem\n"
            "ptxas info    : Compiling entry function 'k_clean_gemv' for 'sm_75'\n"
            "ptxas info    : Function properties for k_clean_gemv\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 64 registers, 4096 bytes smem, 384 bytes cmem[0]\n"
            "ptxas info    : Compiling entry function 'k_spilled_moe' for 'sm_75'\n"
            "ptxas info    : Function properties for k_spilled_moe\n"
            "    0 bytes stack frame, 28 bytes spill stores, 36 bytes spill loads\n"
            "ptxas info    : Used 64 registers, 8192 bytes smem, 448 bytes cmem[0]\n"
        )
        parsed_spills = parse_ptxas_verbose_output(sample_ptxas)
        assert len(parsed_spills) == 2, parsed_spills
        assert parsed_spills[0].name == "k_clean_gemv" and not parsed_spills[0].has_spill
        assert parsed_spills[0].regs == 64 and parsed_spills[0].smem_bytes == 4096
        assert parsed_spills[1].name == "k_spilled_moe" and parsed_spills[1].has_spill
        assert parsed_spills[1].spill_stores == 28 and parsed_spills[1].spill_loads == 36
        assert "sm75_moe_bench.ptx" in BENCH_ONLY_PTX_NAMES

        sample_sass = (
            "\tcode for sm_75\n"
            "\t\tFunction : k_clean_gemv\n"
            "\t.headerflags\t@\"EF_CUDA_TEXMODE_UNIFIED\"\n"
            "        /*0000*/                   IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;\n"
            "        /*0010*/                   ULDC.64 UR4, c[0x0][0x160] ;\n"
            "        /*0020*/                   UIADD3 UR8, UR4, 0x10, URZ ;\n"
            "        /*0030*/                   ULEA UR10, UR8, R0, 0x2 ;\n"
            "        /*0040*/                   IDP.4A.S8.S8 R15, R2, R3, R15 ;\n"
            "        /*0050*/                   NOP ;\n"
            "        /*0060*/                   EXIT ;\n"
        )
        ptxas_map = {k.name: k for k in parsed_spills}
        parsed_ur = parse_cuobjdump_sass_ur(sample_sass, ptxas_map)
        assert len(parsed_ur) == 1, parsed_ur
        u0 = parsed_ur[0]
        assert u0.name == "k_clean_gemv"
        assert u0.r_used == 16, u0
        assert u0.ur_used == 11, u0
        assert u0.total_insts == 6 and u0.uniform_insts == 3, u0
        assert abs(u0.uniform_inst_pct - 50.0) < 1e-6, u0
        assert u0.regs_ptxas == 64 and u0.spill_stores == 0 and u0.spill_loads == 0, u0

    print("ptx_audit self-test PASSED (VBMI + sm_75 PTX + broadcast-WAR + static/dynamic SMEM + spill/UR audits)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Cascade Lake zero-VBMI & Turing sm_75 PTX/SMEM auditor")
    ap.add_argument("--self-test", action="store_true", help="Run built-in auditor self-tests")
    ap.add_argument("--audit-ptx", nargs="+", metavar="PTX", help="Audit compiled .ptx files")
    ap.add_argument(
        "--audit-spills",
        nargs="+",
        metavar="PTX",
        help="Compile production .ptx files with ptxas -O3 -arch=sm_75 -v in parallel and fail on any spill",
    )
    ap.add_argument(
        "--audit-sass-ur",
        nargs="+",
        metavar="PTX",
        help="Compile .ptx -> .cubin and run cuobjdump -sass to report per-kernel (R_used, UR_used, uniform_inst_pct, spill)",
    )
    ap.add_argument(
        "--include-bench",
        action="store_true",
        help="Include bench-only PTX files (e.g. sm75_moe_bench.ptx) in --audit-spills / --audit-sass-ur",
    )
    ap.add_argument("--audit-vbmi", nargs="+", metavar="BIN", help="Audit x86_64 binaries for VBMI/VBMI2 opcodes")
    ap.add_argument(
        "--audit-vbmi-workspace",
        metavar="TARGET_DIR",
        help="Discover exact workspace binaries from Cargo.toml and audit them in TARGET_DIR in parallel",
    )
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), help="Workspace root")
    ap.add_argument("--audit-sources", nargs="?", const=".", metavar="ROOT", help="Audit Rust/CUDA sources for SMEM cap")
    ap.add_argument("--cap", type=int, default=SMEM_CAP_BYTES, help=f"Per-CTA SMEM cap in bytes (default: {SMEM_CAP_BYTES})")
    ap.add_argument(
        "--dynamic-budget",
        action="append",
        default=[],
        metavar="KERNEL=BYTES",
        help="Optional dynamic SMEM budget to sum with static SMEM for a kernel",
    )
    ap.add_argument("--jobs", type=int, default=0, help="Parallel worker count for --audit-vbmi (0=auto)")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    did_work = False
    ok = True

    if args.audit_vbmi or args.audit_vbmi_workspace:
        did_work = True
        bins: List[Path] = [Path(b) for b in (args.audit_vbmi or [])]
        if args.audit_vbmi_workspace:
            tdir = Path(args.audit_vbmi_workspace)
            ws_bins = discover_workspace_binaries(Path(args.root))
            if not ws_bins:
                print(f"ERROR: no workspace binaries discovered under {args.root}", file=sys.stderr)
                return 1
            bins.extend(tdir / b for b in ws_bins)
        vbmi_ok, errs = audit_vbmi_binaries(bins, jobs=args.jobs or None)
        if not vbmi_ok:
            ok = False
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
        elif not args.json:
            print(f"  VBMI audit PASS ({len(bins)} binaries clean)")

    if args.audit_ptx:
        did_work = True
        dyn_budgets: Dict[str, int] = {}
        for item in args.dynamic_budget:
            if "=" not in item:
                print(f"ERROR: invalid --dynamic-budget `{item}` (expected KERNEL=BYTES)", file=sys.stderr)
                return 2
            k, v = item.split("=", 1)
            dyn_budgets[k.strip()] = int(v.strip())
        reports: List[PtxAuditReport] = []
        for p in args.audit_ptx:
            rep = audit_ptx_file(Path(p), cap=args.cap, dynamic_budgets=dyn_budgets or None)
            reports.append(rep)
            if not rep.ok:
                ok = False
                for e in rep.errors:
                    print(f"ERROR: {e}", file=sys.stderr)
            elif not args.json:
                dyn_note = f", dynamic_smem_kernels={len(rep.dynamic_scopes)}" if rep.dynamic_scopes else ""
                print(
                    f"  PTX clean: {Path(p).name} (max_static_smem={rep.max_static_smem} B <= {args.cap} B{dyn_note})"
                )
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": ok,
                        "cap_bytes": args.cap,
                        "reports": [
                            {
                                "path": r.path,
                                "ok": r.ok,
                                "max_static_smem": r.max_static_smem,
                                "dynamic_scopes": r.dynamic_scopes,
                                "dynamic_symbols": r.dynamic_symbols,
                                "errors": r.errors,
                            }
                            for r in reports
                        ],
                    },
                    indent=2,
                )
            )
        elif ok:
            total_dyn = sum(len(r.dynamic_scopes) for r in reports)
            print(f"  sm_75 PTX & SMEM audit PASS ({len(reports)} kernels clean, {total_dyn} dynamic-SMEM entries tracked)")

    if args.audit_spills:
        did_work = True
        spill_ok, spill_reports, spill_errs = audit_ptx_spills(
            [Path(p) for p in args.audit_spills],
            jobs=args.jobs or None,
            include_bench=args.include_bench,
        )
        if not spill_ok:
            ok = False
            for e in spill_errs:
                print(f"ERROR: {e}", file=sys.stderr)
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": spill_ok,
                        "reports": spill_reports,
                        "errors": spill_errs,
                    },
                    indent=2,
                )
            )
        elif spill_ok:
            tot_k = sum(r["kernels"] for r in spill_reports)
            print(
                f"  sm_75 ptxas spill audit PASS ({len(spill_reports)} PTX modules, {tot_k} kernels, 0 spills)"
            )

    if args.audit_sass_ur:
        did_work = True
        ur_ok, ur_reports, ur_errs = audit_ptx_sass_ur(
            [Path(p) for p in args.audit_sass_ur],
            jobs=args.jobs or None,
            include_bench=args.include_bench,
        )
        if not ur_ok:
            ok = False
            for e in ur_errs:
                print(f"ERROR: {e}", file=sys.stderr)
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": ur_ok,
                        "reports": ur_reports,
                        "errors": ur_errs,
                    },
                    indent=2,
                )
            )
        elif ur_ok:
            for rep in ur_reports:
                pname = Path(rep["path"]).name
                print(f"=== SASS UR/R report: {pname} ({len(rep['kernels'])} kernels) ===")
                print(f"{'kernel':<56} {'R':>4} {'UR':>4} {'uni%':>6} {'occ%':>6} {'stB':>5} {'ldB':>5}")
                for k in rep["kernels"]:
                    print(
                        f"{k['name']:<56} {k['regs_ptxas']:>4} {k['ur_used']:>4} "
                        f"{k['uniform_inst_pct']:>6.1f} {k['occupancy_pct']:>6.1f} {k['spill_stores']:>5} {k['spill_loads']:>5}"
                    )

    if args.audit_sources is not None:
        did_work = True
        findings, meta = audit_sources(Path(args.audit_sources), cap=args.cap)
        if findings:
            ok = False
            for f in findings:
                print(f.format(), file=sys.stderr)
        if args.json:
            print(
                json.dumps(
                    {
                        "ok": len(findings) == 0,
                        "cap_bytes": args.cap,
                        "findings": [f.__dict__ for f in findings],
                        "cuda_extern_shared_sites": meta["extern_shared_sites"],
                    },
                    indent=2,
                )
            )
        elif not findings:
            print(
                f"ptx_audit sources: PASS (0 SMEM findings <= {args.cap} B; "
                f"{meta['extern_shared_sites']} CUDA extern __shared__ sites inventoried)"
            )

    if not did_work:
        ap.print_help(sys.stderr)
        return 2

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
