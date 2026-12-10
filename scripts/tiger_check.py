#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NIX_STORE_PREFIX = "/nix/" + "store/"

STALE_DOCS = (
    "CLAUDE.md",
    "ARCHITECTURE.md",
    "THEORY.md",
    "PLAN.md",
    "DSV41_THEORY.md",
    "DSV41_PLAN.md",
    ".cursorrules",
)

STALE_DIRS = (
    ".github",
    ".claude",
    ".cursor",
    ".agents",
    ".skills",
    "docs",
)

ALLOWED_ROOT_MD = frozenset(
    {
        "README.md",
        "AGENTS.md",
        "GOAL.md",
        "LOOP.md",
        "FRONTIER.md",
    }
)

REQUIRED_SWARM_FILES = (
    "AGENTS.md",
    "GOAL.md",
    "LOOP.md",
    "FRONTIER.jsonl",
    "FRONTIER.md",
    "tiger.layers.yaml",
    "justfile",
    "scripts/verify.sh",
    "scripts/tiger_check.py",
    "scripts/frontier.py",
    "scripts/bench_common.py",
    "scripts/bench_hy4.py",
    "scripts/bench_dsv41.py",
    "scripts/bench_qwen4.py",
    "scripts/eval_fidelity.py",
)

VALID_TOP_LEVEL_YAML_KEYS = frozenset({"schema_version", "workspace", "layers", "rules"})
VALID_LAYER_YAML_KEYS = frozenset(
    {
        "crates",
        "planned_crates",
        "allowed_deps",
        "banned_tokens_lib",
        "banned_tokens_src",
        "allow_unit_tests",
        "require_sim_dep",
        "forbid_unsafe",
    }
)

SMEM_CAP_BYTES = 17_920

FORBIDDEN_PTX_RE = re.compile(
    r"(?:\bm16n8k16\b|\bm16n8k32\b|cp\.async(?:\.bulk)?|\.bf16\b|\.tf32\b|\b(?:__)?nv_bfloat16(?:2)?\b|cuda_bf16\.h|\bwgmma\.)"
)
FORBIDDEN_VBMI_ATTR_RE = re.compile(r"#\s*\[\s*target_feature\s*\([^]]*avx512vbmi2?[^]]*\)\s*\]")
FORBIDDEN_VBMI_INTRINSIC_RE = re.compile(
    r"\b_mm(?:512|256)?_(?:maskz?_)?(?:permutex2?var_epi8|multishift_epi64_epi8|(?:compress|expand)(?:storeu)?_epi(?:8|16)|sh[lr]d[iv]?_epi(?:16|32|64))\b"
)
SMEM_CONST_RE = re.compile(
    r"\bconst\s+([A-Z0-9_]*SMEM_BYTES)\s*:\s*(?:u32|usize|u64|i32)\s*=\s*([0-9][0-9_]*)\s*;"
)
SAFETY_COMMENT_RE = re.compile(r"^SAFETY:\s+\S")
DOC_ATTR_RE = re.compile(r"#!?\s*\[\s*doc\s*=")
UNSAFE_SITE_RE = re.compile(
    r"\bunsafe\s*(?:\{|(?:extern\s+)?fn\s+[A-Za-z_][A-Za-z0-9_]*|impl\b|trait\b|extern\s*\{)"
)
FORBID_UNSAFE_RE = re.compile(r"#!\s*\[\s*forbid\s*\(\s*unsafe_code\s*\)\s*\]")
ATTR_TEST_RE = re.compile(
    r"#\s*\[\s*(?:"
    r"cfg\s*\([^]]*\btest\b[^]]*\)"
    r"|cfg_attr\s*\([^],]*\btest\b[^]]*\)"
    r"|(?:(?:core|std)\s*::\s*(?:prelude\s*::\s*v\d+\s*::\s*)?)?(?:test|bench)"
    r")\s*\]"
)
ALLOW_BANNED_RE = re.compile(r"#!\s*\[\s*allow\s*\([^]]*\b(warnings|dead_code)\b[^]]*\)\s*\]")
UNBOUNDED_MPSC_CALL_RE = re.compile(r"\bmpsc\s*::\s*channel(?:\s*::\s*<[^>]*>)?\s*\(")
UNBOUNDED_MPSC_USE_RE = re.compile(r"\buse\s+[^;]*\bmpsc\s*::\s*(?:\{[^}]*\bchannel\b[^}]*\}|channel\b)")
REPR_C_ATTR_RE = re.compile(r"#\s*\[\s*repr\s*\([^]]*\bC\b[^]]*\)\s*\]")
STRUCT_DECL_RE = re.compile(r"(?:pub(?:\s*\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)")
USIZE_ISIZE_RE = re.compile(r"\b(usize|isize)\b")


@dataclass
class Finding:
    rule: str
    path: str
    line: int
    message: str

    def format(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line > 0 else self.path
        return f"[{self.rule}] {loc}: {self.message}"


@dataclass
class CommentToken:
    kind: str  # "line" or "block"
    line: int
    body: str  # comment text without // or /* */


@dataclass
class LexResult:
    comments: list[CommentToken]
    code_only: str  # strings and comments replaced with spaces/newlines (line numbers preserved)
    code_and_strings: str  # comments replaced with spaces/newlines, strings preserved


def _is_ident_start(ch: str) -> bool:
    return ch == "_" or ch.isalpha()


def _is_ident_cont(ch: str) -> bool:
    return ch == "_" or ch.isalnum()


def _preserve_newlines(segment: str) -> str:
    return "".join("\n" if ch == "\n" else " " for ch in segment)


def lex_source(text: str, is_rust: bool) -> LexResult:
    """Proper lexer for Rust and CUDA-C++ that respects strings, raw strings,
    char literals, lifetimes, escapes, and (nested in Rust) block comments."""
    n = len(text)
    i = 0
    line = 1
    comments: list[CommentToken] = []
    code_only_out: list[str] = []
    code_str_out: list[str] = []

    while i < n:
        ch = text[i]

        # 1. Line comment: // ...
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            start_line = line
            j = i + 2
            while j < n and text[j] != "\n":
                j += 1
            body = text[i + 2 : j]
            comments.append(CommentToken("line", start_line, body))
            spaces = " " * (j - i)
            code_only_out.append(spaces)
            code_str_out.append(spaces)
            i = j
            continue

        # 2. Block comment: /* ... */ (nested in Rust, non-nested in C++/CUDA)
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            start_line = line
            start = i
            i += 2
            depth = 1
            while i < n and depth > 0:
                if text[i] == "\n":
                    line += 1
                    i += 1
                elif is_rust and text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    i += 2
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            raw_seg = text[start:i]
            body = raw_seg[2:-2] if raw_seg.endswith("*/") else raw_seg[2:]
            comments.append(CommentToken("block", start_line, body))
            blanked = _preserve_newlines(raw_seg)
            code_only_out.append(blanked)
            code_str_out.append(blanked)
            continue

        # 3. Rust raw strings: r"...", r#"..."#, br#"..."#, cr#"..."#
        if is_rust and ch in ("r", "b", "c"):
            prev_is_ident = i > 0 and _is_ident_cont(text[i - 1])
            if not prev_is_ident:
                p = i
                if ch in ("b", "c") and p + 1 < n and text[p + 1] == "r":
                    p += 2
                elif ch == "r":
                    p += 1
                else:
                    p = -1
                if p != -1:
                    hashes = 0
                    while p < n and text[p] == "#":
                        hashes += 1
                        p += 1
                    if p < n and text[p] == '"':
                        start = i
                        p += 1
                        closing = '"' + ("#" * hashes)
                        while p < n:
                            if text.startswith(closing, p):
                                p += len(closing)
                                break
                            if text[p] == "\n":
                                line += 1
                            p += 1
                        seg = text[start:p]
                        code_only_out.append(_preserve_newlines(seg))
                        code_str_out.append(seg)
                        i = p
                        continue

        # 4. C++ raw strings in CUDA: R"delim(...)delim"
        if not is_rust and ch == "R" and i + 1 < n and text[i + 1] == '"':
            prev_is_ident = i > 0 and _is_ident_cont(text[i - 1])
            if not prev_is_ident:
                paren = text.find("(", i + 2)
                if paren != -1 and "\n" not in text[i + 2 : paren] and (paren - (i + 2)) <= 16:
                    delim = text[i + 2 : paren]
                    end_marker = ")" + delim + '"'
                    end_pos = text.find(end_marker, paren + 1)
                    if end_pos != -1:
                        end_idx = end_pos + len(end_marker)
                    else:
                        end_idx = n
                    seg = text[i:end_idx]
                    line += seg.count("\n")
                    code_only_out.append(_preserve_newlines(seg))
                    code_str_out.append(seg)
                    i = end_idx
                    continue

        # 5. Byte/C string prefixes in Rust: b"...", c"..."
        if is_rust and ch in ("b", "c") and i + 1 < n and text[i + 1] == '"':
            prev_is_ident = i > 0 and _is_ident_cont(text[i - 1])
            if not prev_is_ident:
                start = i
                i += 2
                while i < n:
                    c = text[i]
                    if c == "\\":
                        if i + 1 < n:
                            if text[i + 1] == "\n":
                                line += 1
                            i += 2
                            continue
                    if c == "\n":
                        line += 1
                    if c == '"':
                        i += 1
                        break
                    i += 1
                seg = text[start:i]
                code_only_out.append(_preserve_newlines(seg))
                code_str_out.append(seg)
                continue

        # 6. Normal double-quoted string literal: "..."
        if ch == '"':
            start = i
            i += 1
            while i < n:
                c = text[i]
                if c == "\\":
                    if i + 1 < n:
                        if text[i + 1] == "\n":
                            line += 1
                        i += 2
                        continue
                if c == "\n":
                    line += 1
                if c == '"':
                    i += 1
                    break
                i += 1
            seg = text[start:i]
            code_only_out.append(_preserve_newlines(seg))
            code_str_out.append(seg)
            continue

        # 7. Rust byte char literal: b'...'
        if is_rust and ch == "b" and i + 1 < n and text[i + 1] == "'":
            prev_is_ident = i > 0 and _is_ident_cont(text[i - 1])
            if not prev_is_ident:
                end_idx = _scan_char_literal(text, i + 1)
                if end_idx is not None:
                    seg = text[i:end_idx]
                    code_only_out.append(_preserve_newlines(seg))
                    code_str_out.append(seg)
                    i = end_idx
                    continue

        # 8. Char literal vs Rust lifetime
        if ch == "'":
            if is_rust:
                end_idx = _scan_char_literal(text, i)
                if end_idx is not None:
                    seg = text[i:end_idx]
                    code_only_out.append(_preserve_newlines(seg))
                    code_str_out.append(seg)
                    i = end_idx
                    continue
                # Otherwise it's a Rust lifetime ('a, 'static, '_)
                code_only_out.append(ch)
                code_str_out.append(ch)
                i += 1
                continue
            else:
                # C++ char literal (or digit separator 1'000)
                if i > 0 and text[i - 1].isalnum() and i + 1 < n and text[i + 1].isalnum():
                    code_only_out.append(ch)
                    code_str_out.append(ch)
                    i += 1
                    continue
                end_idx = _scan_char_literal(text, i)
                if end_idx is not None:
                    seg = text[i:end_idx]
                    code_only_out.append(_preserve_newlines(seg))
                    code_str_out.append(seg)
                    i = end_idx
                    continue

        if ch == "\n":
            line += 1
        code_only_out.append(ch)
        code_str_out.append(ch)
        i += 1

    return LexResult(
        comments=comments,
        code_only="".join(code_only_out),
        code_and_strings="".join(code_str_out),
    )


def _scan_char_literal(text: str, quote_idx: int) -> int | None:
    """Return index right after closing quote if text[quote_idx:] is a char literal, else None."""
    n = len(text)
    if quote_idx >= n or text[quote_idx] != "'":
        return None
    j = quote_idx + 1
    if j >= n or text[j] == "\n":
        return None
    if text[j] == "\\":
        j += 1
        if j >= n or text[j] == "\n":
            return None
        if text[j] == "u" and j + 1 < n and text[j + 1] == "{":
            close_brace = text.find("}", j + 2)
            if close_brace == -1 or "\n" in text[j:close_brace]:
                return None
            j = close_brace + 1
        elif text[j] == "x":
            j += 3
        else:
            j += 1
        if j < n and text[j] == "'":
            return j + 1
        return None
    if text[j] != "'" and j + 1 < n and text[j + 1] == "'":
        return j + 2
    return None


def _strip_yaml_comment(raw: str) -> str:
    in_s = False
    in_d = False
    for idx, ch in enumerate(raw):
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif ch == "#" and not in_s and not in_d and (idx == 0 or raw[idx - 1].isspace()):
            return raw[:idx].rstrip()
    return raw.rstrip()


def parse_layers_yaml_checked(path: Path) -> tuple[dict[str, dict[str, Any]], list[Finding]]:
    """Parse tiger.layers.yaml using pure stdlib and report unknown keys."""
    layers: dict[str, dict[str, Any]] = {}
    findings: list[Finding] = []
    in_layers = False
    cur_layer: str | None = None
    cur_list_key: str | None = None

    for lno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        raw = _strip_yaml_comment(raw_line)
        if not raw.strip():
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        stripped = raw.strip()

        if indent == 0:
            if ":" in stripped:
                top_key = stripped.split(":", 1)[0].strip()
                if top_key not in VALID_TOP_LEVEL_YAML_KEYS:
                    findings.append(
                        Finding("TS-L04", "tiger.layers.yaml", lno, f"unknown top-level YAML key '{top_key}'")
                    )
            in_layers = stripped == "layers:"
            cur_layer = None
            cur_list_key = None
            continue

        if not in_layers:
            continue

        if indent == 2 and stripped.endswith(":"):
            cur_layer = stripped[:-1].strip()
            layers[cur_layer] = {
                "crates": [],
                "planned_crates": [],
                "allowed_deps": [],
                "banned_tokens_lib": [],
                "banned_tokens_src": [],
                "allow_unit_tests": False,
                "require_sim_dep": False,
                "forbid_unsafe": False,
            }
            cur_list_key = None
        elif indent == 4 and cur_layer is not None:
            if ":" in stripped:
                k, v = stripped.split(":", 1)
                k = k.strip()
                v = v.strip()
                if k not in VALID_LAYER_YAML_KEYS:
                    findings.append(
                        Finding(
                            "TS-L04",
                            "tiger.layers.yaml",
                            lno,
                            f"unknown layer key '{k}' in layer '{cur_layer}'",
                        )
                    )
                    cur_list_key = None
                    continue
                if not v:
                    cur_list_key = k
                    layers[cur_layer].setdefault(k, [])
                elif v == "[]":
                    cur_list_key = None
                    layers[cur_layer][k] = []
                else:
                    cur_list_key = None
                    if v.lower() in ("true", "false"):
                        layers[cur_layer][k] = v.lower() == "true"
                    else:
                        layers[cur_layer][k] = v.strip("'\"")
        elif indent >= 6 and cur_layer is not None and cur_list_key is not None:
            if stripped.startswith("- "):
                val = stripped[2:].strip().strip("'\"")
                layers[cur_layer][cur_list_key].append(val)

    return layers, findings


def parse_layers_yaml(path: Path) -> dict[str, dict[str, Any]]:
    layers, _ = parse_layers_yaml_checked(path)
    return layers


def parse_workspace_members(cargo_toml: Path) -> list[str]:
    text = cargo_toml.read_text(encoding="utf-8")
    m = re.search(r"members\s*=\s*\[(.*?)\]", text, re.DOTALL)
    if not m:
        return []
    return re.findall(r'"([^"]+)"', m.group(1))


_DEP_SECTION_RE = re.compile(
    r"^(?:target\.[^]]+\.)?(?:dependencies|dev-dependencies|build-dependencies)(?:\.([A-Za-z0-9_-]+))?$"
)


def parse_crate_manifest_details(cargo_toml: Path) -> tuple[str, list[tuple[str, int, str | None]]]:
    """Return (crate_name, [(dep_package_name, line_no, optional_path_str)]).
    Handles [dependencies], [dev-dependencies], [build-dependencies],
    [target.<cfg>.*dependencies], and [dependencies.<name>] subtables."""
    text = cargo_toml.read_text(encoding="utf-8")
    name = cargo_toml.parent.name
    deps: list[tuple[str, int, str | None]] = []
    section = ""
    subtable_dep: str | None = None
    subtable_line = 0
    subtable_pkg: str | None = None
    subtable_path: str | None = None

    def _flush_subtable() -> None:
        nonlocal subtable_dep, subtable_line, subtable_pkg, subtable_path
        if subtable_dep is not None:
            deps.append((subtable_pkg or subtable_dep, subtable_line, subtable_path))
            subtable_dep = None
            subtable_line = 0
            subtable_pkg = None
            subtable_path = None

    for lno, raw_line in enumerate(text.splitlines(), 1):
        s = _strip_yaml_comment(raw_line).strip()
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            _flush_subtable()
            section = s[1:-1].strip()
            m_sec = _DEP_SECTION_RE.match(section)
            if m_sec and m_sec.group(1):
                subtable_dep = m_sec.group(1)
                subtable_line = lno
            continue
        if section == "package" and s.startswith("name"):
            m = re.match(r'name\s*=\s*"([^"]+)"', s)
            if m:
                name = m.group(1)
        elif subtable_dep is not None:
            m_pkg = re.match(r'package\s*=\s*"([^"]+)"', s)
            if m_pkg:
                subtable_pkg = m_pkg.group(1)
            m_path = re.match(r'path\s*=\s*"([^"]+)"', s)
            if m_path:
                subtable_path = m_path.group(1)
        else:
            m_sec = _DEP_SECTION_RE.match(section)
            if m_sec and not m_sec.group(1):
                m_kv = re.match(r"^([A-Za-z0-9_-]+)\s*=\s*(.*)$", s)
                if m_kv:
                    dep_key = m_kv.group(1)
                    rhs = m_kv.group(2)
                    m_pkg = re.search(r'\bpackage\s*=\s*"([^"]+)"', rhs)
                    m_path = re.search(r'\bpath\s*=\s*"([^"]+)"', rhs)
                    deps.append((m_pkg.group(1) if m_pkg else dep_key, lno, m_path.group(1) if m_path else None))

    _flush_subtable()
    return name, deps


def parse_crate_manifest(cargo_toml: Path) -> tuple[str, list[str]]:
    name, dep_details = parse_crate_manifest_details(cargo_toml)
    seen: set[str] = set()
    ordered: list[str] = []
    for dname, _, _ in dep_details:
        if dname not in seen:
            seen.add(dname)
            ordered.append(dname)
    return name, ordered


def check_ts_l01(root: Path) -> list[Finding]:
    findings: list[Finding] = []
    ws_toml = root / "Cargo.toml"
    lock_path = root / "Cargo.lock"
    if not ws_toml.exists():
        return [Finding("TS-L01", "Cargo.toml", 0, "missing workspace Cargo.toml")]
    if not lock_path.exists():
        return [Finding("TS-L01", "Cargo.lock", 0, "missing Cargo.lock")]

    members = parse_workspace_members(ws_toml)
    workspace_names: set[str] = set()
    for rel in members:
        mpath = root / rel / "Cargo.toml"
        if mpath.exists():
            cname, _ = parse_crate_manifest(mpath)
            workspace_names.add(cname)
        else:
            workspace_names.add(Path(rel).name)

    # Check root [workspace.dependencies] for forbidden external dependencies
    in_ws_deps = False
    for idx, raw_line in enumerate(ws_toml.read_text(encoding="utf-8").splitlines(), 1):
        s = _strip_yaml_comment(raw_line).strip()
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            in_ws_deps = s[1:-1].strip() == "workspace.dependencies"
            continue
        if in_ws_deps:
            m_kv = re.match(r"^([A-Za-z0-9_-]+)\s*=", s)
            if m_kv and m_kv.group(1) not in workspace_names:
                findings.append(
                    Finding(
                        "TS-L01",
                        "Cargo.toml",
                        idx,
                        f"external workspace dependency '{m_kv.group(1)}' forbidden",
                    )
                )

    # Check every crate manifest under crates/ for non-workspace or external-path deps
    crates_dir = root / "crates"
    if crates_dir.is_dir():
        crates_resolved = crates_dir.resolve()
        for manifest in sorted(crates_dir.glob("*/Cargo.toml")):
            rel_m = manifest.relative_to(root).as_posix()
            _, dep_details = parse_crate_manifest_details(manifest)
            for dep_name, lno, dep_path in dep_details:
                if workspace_names and dep_name not in workspace_names:
                    findings.append(
                        Finding(
                            "TS-L01",
                            rel_m,
                            lno,
                            f"external crate dependency '{dep_name}' forbidden in manifest",
                        )
                    )
                if dep_path is not None:
                    resolved_target = (manifest.parent / dep_path).resolve()
                    try:
                        resolved_target.relative_to(crates_resolved)
                    except ValueError:
                        findings.append(
                            Finding(
                                "TS-L01",
                                rel_m,
                                lno,
                                f"dependency '{dep_name}' path '{dep_path}' escapes workspace crates/",
                            )
                        )

    cur_name: str | None = None
    for idx, line in enumerate(lock_path.read_text(encoding="utf-8").splitlines(), 1):
        s = line.strip()
        if s == "[[package]]":
            cur_name = None
        elif s.startswith("name = "):
            m = re.match(r'name\s*=\s*"([^"]+)"', s)
            if m:
                cur_name = m.group(1)
                if workspace_names and cur_name not in workspace_names:
                    findings.append(
                        Finding(
                            "TS-L01",
                            "Cargo.lock",
                            idx,
                            f"external crate '{cur_name}' forbidden (workspace-only Cargo.lock required)",
                        )
                    )
        elif s.startswith("source = "):
            findings.append(
                Finding(
                    "TS-L01",
                    "Cargo.lock",
                    idx,
                    f"external dependency source on package '{cur_name or '?'}' (zero external crates allowed)",
                )
            )
    return findings


def _has_adjacent_safety(
    raw_lines: list[str],
    safety_lines: set[int],
    unsafe_lno: int,
    is_block: bool,
) -> bool:
    if unsafe_lno in safety_lines:
        return True
    non_attr_seen = 0
    total_non_empty = 0
    k = unsafe_lno - 1
    while k >= 1 and non_attr_seen < 3 and total_non_empty < 8:
        s = raw_lines[k - 1].strip()
        if s:
            if k in safety_lines:
                return True
            total_non_empty += 1
            if not s.startswith("#["):
                non_attr_seen += 1
        k -= 1
    if is_block:
        k = unsafe_lno + 1
        n_lines = len(raw_lines)
        while k <= n_lines:
            s = raw_lines[k - 1].strip()
            if s:
                return k in safety_lines
            k += 1
    return False


def _find_repr_c_usize_fields(code_only: str) -> list[tuple[int, str, str]]:
    """Return [(line_no, struct_name, bad_type)] for usize/isize fields inside #[repr(C...)] structs."""
    results: list[tuple[int, str, str]] = []
    n = len(code_only)
    for m_attr in REPR_C_ATTR_RE.finditer(code_only):
        pos = m_attr.end()
        while pos < n:
            while pos < n and code_only[pos].isspace():
                pos += 1
            if pos < n and code_only[pos] == "#":
                bracket = code_only.find("[", pos)
                if bracket == -1:
                    break
                depth = 1
                j = bracket + 1
                while j < n and depth > 0:
                    if code_only[j] == "[":
                        depth += 1
                    elif code_only[j] == "]":
                        depth -= 1
                    j += 1
                pos = j
                continue
            break
        m_struct = STRUCT_DECL_RE.match(code_only, pos)
        if not m_struct:
            continue
        struct_name = m_struct.group(1)
        scan = m_struct.end()
        brace_idx = -1
        while scan < n:
            ch = code_only[scan]
            if ch == "{":
                brace_idx = scan
                break
            if ch in (";", "("):
                break
            scan += 1
        if brace_idx == -1:
            continue
        depth = 1
        j = brace_idx + 1
        while j < n and depth > 0:
            if code_only[j] == "{":
                depth += 1
            elif code_only[j] == "}":
                depth -= 1
            j += 1
        body_start = brace_idx + 1
        body = code_only[body_start : j - 1]
        # Split fields at top-level commas (outside (), [], <>)
        field_spans: list[tuple[int, int]] = []
        f_start = 0
        nest = 0
        for idx_c, ch in enumerate(body):
            if ch in "([<":
                nest += 1
            elif ch in ")]>":
                nest = max(0, nest - 1)
            elif ch == "," and nest == 0:
                field_spans.append((f_start, idx_c))
                f_start = idx_c + 1
        if f_start < len(body):
            field_spans.append((f_start, len(body)))
        for fs, fe in field_spans:
            seg = body[fs:fe]
            m_colon = re.search(r"(?<!:):(?!:)", seg)
            if not m_colon:
                continue
            type_start = m_colon.end()
            type_slice = seg[type_start:]
            for bm in USIZE_ISIZE_RE.finditer(type_slice):
                abs_pos = body_start + fs + type_start + bm.start()
                lno = code_only.count("\n", 0, abs_pos) + 1
                results.append((lno, struct_name, bm.group(1)))
    return results


def _find_token_occurrences(code_only: str, token: str) -> list[int]:
    if "::" in token:
        parts = [re.escape(p) for p in token.split("::")]
        pat = re.compile(r"\b" + r"\s*::\s*".join(parts) + r"\b")
    else:
        pat = re.compile(r"\b" + re.escape(token) + r"\b")
    lines: list[int] = []
    for m in pat.finditer(code_only):
        line_no = code_only.count("\n", 0, m.start()) + 1
        lines.append(line_no)
    return lines


def check_workspace(root: Path) -> list[Finding]:
    findings: list[Finding] = []
    root = root.resolve()

    # TS-L07: Required swarm operational files, root *.md allowlist, zero stale docs/CI/agent dirs or raw ledgers
    for rel in REQUIRED_SWARM_FILES:
        if not (root / rel).is_file():
            findings.append(Finding("TS-L07", rel, 0, "required swarm operational file missing"))
    for stale in STALE_DOCS:
        if (root / stale).exists():
            findings.append(Finding("TS-L07", stale, 0, "stale narrative doc or editor rules file must be removed"))
    for stale_dir in STALE_DIRS:
        if (root / stale_dir).exists():
            findings.append(Finding("TS-L07", stale_dir, 0, "stale docs/CI/agent directory must be removed"))
    for p in sorted(root.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() == ".md" and p.name not in ALLOWED_ROOT_MD:
            findings.append(
                Finding(
                    "TS-L07",
                    p.name,
                    0,
                    f"unexpected root markdown '{p.name}' (allowed: {', '.join(sorted(ALLOWED_ROOT_MD))})",
                )
            )
        if p.name == "ledger.jsonl" or p.name.endswith("_ledger.jsonl"):
            findings.append(
                Finding(
                    "TS-L07",
                    p.name,
                    0,
                    f"raw scratch ledger '{p.name}' must not be committed to repo root (record milestones in FRONTIER.jsonl)",
                )
            )

    # TS-L01: Zero external crates in Cargo.lock and workspace Cargo.toml manifests
    findings.extend(check_ts_l01(root))

    # Load tiger.layers.yaml with strict key validation
    layers_path = root / "tiger.layers.yaml"
    layers: dict[str, dict[str, Any]] = {}
    crate_to_layer: dict[str, str] = {}
    active_declared: dict[str, str] = {}
    if layers_path.is_file():
        layers, yaml_findings = parse_layers_yaml_checked(layers_path)
        findings.extend(yaml_findings)
        for lname, lcfg in layers.items():
            for cname in lcfg.get("crates", []):
                crate_to_layer[cname] = lname
                active_declared[cname] = lname
            for cname in lcfg.get("planned_crates", []):
                crate_to_layer.setdefault(cname, lname)

    # Layer dependency direction check + workspace member synchronization (part of TS-L04)
    crates_dir = root / "crates"
    ws_toml = root / "Cargo.toml"
    present_crates: dict[str, list[str]] = {}
    if crates_dir.is_dir() and ws_toml.is_file():
        ws_members = set(parse_workspace_members(ws_toml))
        disk_members = {f"crates/{m.parent.name}" for m in sorted(crates_dir.glob("*/Cargo.toml"))}
        for extra in sorted(disk_members - ws_members):
            findings.append(
                Finding("TS-L04", f"{extra}/Cargo.toml", 0, f"crate '{extra}' under crates/ is missing from workspace Cargo.toml members")
            )
        for missing_m in sorted(ws_members - disk_members):
            findings.append(
                Finding("TS-L04", "Cargo.toml", 0, f"workspace member '{missing_m}' does not exist under crates/")
            )

    if crates_dir.is_dir() and layers:
        for manifest in sorted(crates_dir.glob("*/Cargo.toml")):
            cname, deps = parse_crate_manifest(manifest)
            present_crates[cname] = deps
            rel_m = manifest.relative_to(root).as_posix()
            if cname not in crate_to_layer:
                findings.append(
                    Finding("TS-L04", rel_m, 0, f"crate '{cname}' missing from tiger.layers.yaml")
                )
                continue
            src_layer = crate_to_layer[cname]
            allowed = set(layers[src_layer].get("allowed_deps", []))
            for dep in deps:
                if dep in crate_to_layer:
                    dep_layer = crate_to_layer[dep]
                    if dep_layer not in allowed:
                        findings.append(
                            Finding(
                                "TS-L04",
                                rel_m,
                                0,
                                f"layer violation: '{cname}' ({src_layer}) cannot depend on '{dep}' ({dep_layer})",
                            )
                        )

        for declared_crate, lname in sorted(active_declared.items()):
            if declared_crate not in present_crates:
                findings.append(
                    Finding(
                        "TS-L04",
                        "tiger.layers.yaml",
                        0,
                        f"active crate '{declared_crate}' in layer '{lname}' does not exist under crates/ (move to planned_crates if not yet created)",
                    )
                )

        # Automated offline DST/differential onboarding gate (part of TS-L03):
        sim_crates = [
            cname
            for cname in sorted(present_crates)
            if cname in crate_to_layer
            and bool(layers[crate_to_layer[cname]].get("require_sim_dep", False))
        ]
        if sim_crates:
            sim_manifest = crates_dir / "ti-sim" / "Cargo.toml"
            sim_deps = set(present_crates.get("ti-sim", []))
            sim_code_chunks: list[str] = []
            sim_dir = crates_dir / "ti-sim"
            if sim_dir.is_dir():
                for sim_rs in sorted(sim_dir.rglob("*.rs")):
                    sim_text = sim_rs.read_text(encoding="utf-8", errors="replace")
                    sim_code_chunks.append(lex_source(sim_text, is_rust=True).code_only)
            sim_code = "\n".join(sim_code_chunks)
            for mc in sim_crates:
                if not sim_manifest.is_file() or mc not in sim_deps:
                    findings.append(
                        Finding(
                            "TS-L03",
                            "crates/ti-sim/Cargo.toml",
                            0,
                            f"model crate '{mc}' must be a dependency of ti-sim for offline DST/differential verification",
                        )
                    )
                rust_ident = mc.replace("-", "_")
                if not re.search(r"\b" + re.escape(rust_ident) + r"\b", sim_code):
                    findings.append(
                        Finding(
                            "TS-L03",
                            "crates/ti-sim/src/lib.rs",
                            0,
                            f"model crate '{mc}' (`{rust_ident}`) has no offline DST/differential coverage in crates/ti-sim",
                        )
                    )

        # Verification crates with forbid_unsafe: true must declare #![forbid(unsafe_code)] on entrypoints.
        for cname in sorted(present_crates):
            if cname not in crate_to_layer:
                continue
            if not bool(layers[crate_to_layer[cname]].get("forbid_unsafe", False)):
                continue
            cdir = crates_dir / cname
            entrypoints: list[Path] = []
            if (cdir / "src" / "lib.rs").is_file():
                entrypoints.append(cdir / "src" / "lib.rs")
            if (cdir / "src" / "main.rs").is_file():
                entrypoints.append(cdir / "src" / "main.rs")
            bin_dir = cdir / "src" / "bin"
            if bin_dir.is_dir():
                entrypoints.extend(sorted(bin_dir.glob("*.rs")))
            tests_dir = cdir / "tests"
            if tests_dir.is_dir():
                entrypoints.extend(sorted(tests_dir.glob("*.rs")))
                entrypoints.extend(sorted(tests_dir.glob("*/main.rs")))
            for ep in entrypoints:
                ep_text = ep.read_text(encoding="utf-8", errors="replace")
                ep_code = lex_source(ep_text, is_rust=True).code_only
                if not FORBID_UNSAFE_RE.search(ep_code):
                    findings.append(
                        Finding(
                            "TS-L03",
                            ep.relative_to(root).as_posix(),
                            1,
                            f"verification crate '{cname}' entrypoint must declare #![forbid(unsafe_code)]",
                        )
                    )

    # Scan crates/**/*.{rs,cu,cuh,h}
    if crates_dir.is_dir():
        source_files = sorted(
            p for p in crates_dir.rglob("*") if p.is_file() and p.suffix in (".rs", ".cu", ".cuh", ".h")
        )
        for path in source_files:
            rel = path.relative_to(root).as_posix()
            parts = path.relative_to(crates_dir).parts
            crate_name = parts[0] if parts else ""
            layer_name = crate_to_layer.get(crate_name, "")
            layer_cfg = layers.get(layer_name, {})
            is_rust = path.suffix == ".rs"
            text = path.read_text(encoding="utf-8", errors="replace")
            raw_lines = text.splitlines()

            # TS-L05: Zero hardcoded nix store paths
            if NIX_STORE_PREFIX in text:
                for lno, ln in enumerate(raw_lines, 1):
                    if NIX_STORE_PREFIX in ln:
                        findings.append(
                            Finding("TS-L05", rel, lno, f"hardcoded {NIX_STORE_PREFIX} path forbidden")
                        )

            lexed = lex_source(text, is_rust=is_rust)
            file_forbids_unsafe = bool(layer_cfg.get("forbid_unsafe", False)) or (
                is_rust and bool(FORBID_UNSAFE_RE.search(lexed.code_only))
            )

            # TS-L02: Zero prose comments outside single-line // SAFETY: <reason>
            safety_lines: set[int] = set()
            for tok in lexed.comments:
                if tok.kind == "block":
                    findings.append(
                        Finding(
                            "TS-L02",
                            rel,
                            tok.line,
                            "block comment forbidden (only concise single-line `// SAFETY: ...` allowed)",
                        )
                    )
                else:
                    body = tok.body.strip()
                    if not SAFETY_COMMENT_RE.match(body):
                        findings.append(
                            Finding(
                                "TS-L02",
                                rel,
                                tok.line,
                                "prose comment forbidden (only concise single-line `// SAFETY: ...` allowed)",
                            )
                        )
                    elif file_forbids_unsafe:
                        findings.append(
                            Finding(
                                "TS-L02",
                                rel,
                                tok.line,
                                "`// SAFETY:` comment forbidden in `#![forbid(unsafe_code)]` crate/file",
                            )
                        )
                    else:
                        safety_lines.add(tok.line)

            if is_rust:
                # TS-L02: Ban #[doc = "..."] / #![doc = "..."]
                for m_doc in DOC_ATTR_RE.finditer(lexed.code_only):
                    lno = lexed.code_only.count("\n", 0, m_doc.start()) + 1
                    findings.append(
                        Finding("TS-L02", rel, lno, "`#[doc = ...]` prose attribute forbidden")
                    )

                # TS-L02: Require // SAFETY: adjacent to every unsafe block/fn/impl/trait/extern
                for m_u in UNSAFE_SITE_RE.finditer(lexed.code_only):
                    lno = lexed.code_only.count("\n", 0, m_u.start()) + 1
                    is_blk = m_u.group(0).rstrip().endswith("{")
                    if not _has_adjacent_safety(raw_lines, safety_lines, lno, is_block=is_blk):
                        findings.append(
                            Finding(
                                "TS-L02",
                                rel,
                                lno,
                                "unsafe block/item missing adjacent `// SAFETY: <invariant>` comment",
                            )
                        )

                is_verification = bool(layer_cfg.get("allow_unit_tests", False))
                is_src = len(parts) >= 2 and parts[1] == "src"
                is_bin = len(parts) >= 3 and parts[1] == "src" and parts[2] == "bin"
                is_example_or_bench = len(parts) >= 2 and parts[1] in ("examples", "benches")

                # TS-L03: Zero inline unit test attributes in production crates
                if not is_verification:
                    for m in ATTR_TEST_RE.finditer(lexed.code_only):
                        lno = lexed.code_only.count("\n", 0, m.start()) + 1
                        findings.append(
                            Finding(
                                "TS-L03",
                                rel,
                                lno,
                                f"inline unit test attribute `{m.group(0).strip()}` forbidden in production crate (use crates/ti-sim)",
                            )
                        )

                # TS-L04: Determinism & banned tokens per tiger.layers.yaml (incl. examples/benches)
                if (is_src or is_example_or_bench) and not is_verification:
                    banned: list[str] = []
                    if is_src and not is_bin:
                        banned.extend(layer_cfg.get("banned_tokens_lib", []))
                    banned.extend(layer_cfg.get("banned_tokens_src", []))
                    seen_tok: set[str] = set()
                    for tok_name in banned:
                        if tok_name in seen_tok:
                            continue
                        seen_tok.add(tok_name)
                        for lno in _find_token_occurrences(lexed.code_only, tok_name):
                            findings.append(
                                Finding(
                                    "TS-L04",
                                    rel,
                                    lno,
                                    f"forbidden non-deterministic primitive `{tok_name}` in layer `{layer_name}`",
                                )
                            )

                # TS-L06: Zero static avx512vbmi attrs/intrinsics + per-CTA *_SMEM_BYTES <= 17,920 B
                for m_vbmi in FORBIDDEN_VBMI_ATTR_RE.finditer(lexed.code_and_strings):
                    lno = lexed.code_and_strings.count("\n", 0, m_vbmi.start()) + 1
                    findings.append(
                        Finding(
                            "TS-L06",
                            rel,
                            lno,
                            f"forbidden Cascade Lake VBMI target_feature `{m_vbmi.group(0).strip()}`",
                        )
                    )
                for m_intr in FORBIDDEN_VBMI_INTRINSIC_RE.finditer(lexed.code_only):
                    lno = lexed.code_only.count("\n", 0, m_intr.start()) + 1
                    findings.append(
                        Finding(
                            "TS-L06",
                            rel,
                            lno,
                            f"forbidden Cascade Lake AVX-512 VBMI/VBMI2 intrinsic `{m_intr.group(0)}`",
                        )
                    )
                for m_smem in SMEM_CONST_RE.finditer(lexed.code_only):
                    cname_s = m_smem.group(1)
                    if "PER_SM" in cname_s:
                        continue
                    sval = int(m_smem.group(2).replace("_", ""))
                    if sval > SMEM_CAP_BYTES:
                        lno = lexed.code_only.count("\n", 0, m_smem.start()) + 1
                        findings.append(
                            Finding(
                                "TS-L06",
                                rel,
                                lno,
                                f"per-CTA SMEM constant `{cname_s} = {sval}` exceeds Turing sm_75 cap ({SMEM_CAP_BYTES} B)",
                            )
                        )

                # TS-L08: TigerStyle static checks in production crates (excl. ti-sim & src/bin/)
                if not is_verification and not is_bin:
                    for m_allow in ALLOW_BANNED_RE.finditer(lexed.code_only):
                        lno = lexed.code_only.count("\n", 0, m_allow.start()) + 1
                        findings.append(
                            Finding(
                                "TS-L08",
                                rel,
                                lno,
                                f"crate-wide `#![allow({m_allow.group(1)})]` forbidden in production crate",
                            )
                        )
                    for m_ch in UNBOUNDED_MPSC_CALL_RE.finditer(lexed.code_only):
                        lno = lexed.code_only.count("\n", 0, m_ch.start()) + 1
                        findings.append(
                            Finding(
                                "TS-L08",
                                rel,
                                lno,
                                "unbounded `mpsc::channel()` forbidden in production crate (use bounded `mpsc::sync_channel(CAP)`)",
                            )
                        )
                    for m_uch in UNBOUNDED_MPSC_USE_RE.finditer(lexed.code_only):
                        lno = lexed.code_only.count("\n", 0, m_uch.start()) + 1
                        findings.append(
                            Finding(
                                "TS-L08",
                                rel,
                                lno,
                                "importing unbounded `mpsc::channel` forbidden in production crate (use `mpsc::sync_channel`)",
                            )
                        )
                    for lno, sname, bad_ty in _find_repr_c_usize_fields(lexed.code_only):
                        findings.append(
                            Finding(
                                "TS-L08",
                                rel,
                                lno,
                                f"#[repr(C)] struct `{sname}` uses pointer-width `{bad_ty}` field (use explicit fixed-width u32/u64/i32/i64)",
                            )
                        )
            else:
                # TS-L06: Zero forbidden sm_80+ PTX opcodes/types in .cu/.cuh/.h
                for lno, ln in enumerate(lexed.code_and_strings.splitlines(), 1):
                    m = FORBIDDEN_PTX_RE.search(ln)
                    if m:
                        findings.append(
                            Finding(
                                "TS-L06",
                                rel,
                                lno,
                                f"forbidden sm_80+ PTX opcode/type `{m.group(0)}` in Turing sm_75 CUDA kernel",
                            )
                        )

    # TS-L05 in scripts/
    scripts_dir = root / "scripts"
    if scripts_dir.is_dir():
        for script_file in sorted(scripts_dir.rglob("*")):
            if not script_file.is_file() or script_file.suffix in (".pyc", ".pyo"):
                continue
            if "__pycache__" in script_file.parts:
                continue
            rel = script_file.relative_to(root).as_posix()
            raw_s = script_file.read_text(encoding="utf-8", errors="replace")
            if NIX_STORE_PREFIX in raw_s:
                for lno, ln in enumerate(raw_s.splitlines(), 1):
                    if NIX_STORE_PREFIX in ln:
                        findings.append(
                            Finding("TS-L05", rel, lno, f"hardcoded {NIX_STORE_PREFIX} path forbidden in script")
                        )

    # TS-L05 & TS-L07 in configs/
    configs_dir = root / "configs"
    if configs_dir.is_dir():
        for cfg_file in sorted(configs_dir.rglob("*.json")):
            rel = cfg_file.relative_to(root).as_posix()
            raw_cfg = cfg_file.read_text(encoding="utf-8")
            try:
                json.loads(raw_cfg)
            except json.JSONDecodeError as exc:
                findings.append(
                    Finding("TS-L07", rel, exc.lineno, f"invalid JSON in config: {exc.msg}")
                )
            for lno, ln in enumerate(raw_cfg.splitlines(), 1):
                if NIX_STORE_PREFIX in ln:
                    findings.append(
                        Finding("TS-L05", rel, lno, f"hardcoded {NIX_STORE_PREFIX} path forbidden in config")
                    )

    return findings


def _write_clean_fixture(base: Path) -> None:
    (base / "scripts").mkdir(parents=True, exist_ok=True)
    (base / "configs").mkdir(parents=True, exist_ok=True)
    (base / "crates" / "ti-kv" / "src").mkdir(parents=True, exist_ok=True)
    (base / "crates" / "ti-cuda" / "kernels").mkdir(parents=True, exist_ok=True)
    (base / "crates" / "ti-sim" / "tests").mkdir(parents=True, exist_ok=True)

    for rel in REQUIRED_SWARM_FILES:
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if rel == "tiger.layers.yaml":
            p.write_text(
                """schema_version: 1
layers:
  deterministic_core:
    crates:
      - ti-kv
    allowed_deps:
      - deterministic_core
    banned_tokens_lib:
      - HashMap
      - HashSet
      - SystemTime
      - Instant::now
      - thread::spawn
      - RandomState
      - DefaultHasher
      - std::env
      - thread::Builder
      - thread::scope
      - UNIX_EPOCH
  engine_runtime:
    crates:
      - ti-cuda
    planned_crates:
      - ti-moe
    allowed_deps:
      - deterministic_core
      - engine_runtime
    banned_tokens_src:
      - HashMap
      - HashSet
  model_engines:
    crates: []
    planned_crates:
      - ti-qwen4
      - ti-ergo
    allowed_deps:
      - deterministic_core
      - engine_runtime
    banned_tokens_src:
      - HashMap
      - HashSet
    require_sim_dep: true
  verification:
    crates:
      - ti-sim
    allowed_deps:
      - deterministic_core
      - engine_runtime
      - model_engines
      - verification
    allow_unit_tests: true
    forbid_unsafe: true
""",
                encoding="utf-8",
            )
        else:
            p.write_text("ok\n", encoding="utf-8")

    (base / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/ti-kv", "crates/ti-cuda", "crates/ti-sim"]\n',
        encoding="utf-8",
    )
    (base / "Cargo.lock").write_text(
        'version = 4\n\n[[package]]\nname = "ti-kv"\nversion = "0.1.0"\n\n'
        '[[package]]\nname = "ti-cuda"\nversion = "0.1.0"\n\n'
        '[[package]]\nname = "ti-sim"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (base / "crates" / "ti-kv" / "Cargo.toml").write_text(
        '[package]\nname = "ti-kv"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    (base / "crates" / "ti-cuda" / "Cargo.toml").write_text(
        '[package]\nname = "ti-cuda"\nversion = "0.1.0"\n[dependencies]\nti-kv = { path = "../ti-kv" }\n',
        encoding="utf-8",
    )
    (base / "crates" / "ti-sim" / "Cargo.toml").write_text(
        '[package]\nname = "ti-sim"\nversion = "0.1.0"\n[dependencies]\nti-kv = { path = "../ti-kv" }\n',
        encoding="utf-8",
    )
    # Exercise tricky Rust lexer constructs: URLs, raw strings, char '/', lifetimes, SAFETY + FFI fn ptr
    (base / "crates" / "ti-kv" / "src" / "lib.rs").write_text(
        'pub const URL: &str = "http://127.0.0.1:8080/v1/models";\n'
        'pub const RAW: &str = r#"// not a comment /* nope */ #[test] HashMap"#;\n'
        'pub const RAW2: &str = r##"has "# // still string"##;\n'
        'pub const ESC: &str = "quote \\" // still string";\n'
        'pub type RawFnPtr = unsafe extern "C" fn(u32) -> u32;\n'
        "#[repr(C)]\n"
        "pub struct CleanWire { pub a: u64, pub b: u32 }\n"
        "pub fn slash<'a>(s: &'a str) -> bool {\n"
        "    let c = '/';\n"
        "    let b = b'/';\n"
        "    // SAFETY: pointer is aligned and non-null\n"
        "    let _ = unsafe { (c, b) };\n"
        "    s.contains(\"//\")\n"
        "}\n",
        encoding="utf-8",
    )
    (base / "crates" / "ti-cuda" / "kernels" / "ok.cu").write_text(
        '#include <cuda_fp16.h>\n'
        'extern "C" __global__ void k(float* out) {\n'
        '    // SAFETY: caller ensures grid covers N\n'
        '    out[0] = 1.0f;\n'
        '}\n',
        encoding="utf-8",
    )
    (base / "crates" / "ti-sim" / "tests" / "dst.rs").write_text(
        "#![forbid(unsafe_code)]\n#[test]\nfn sim_ok() { assert_eq!(1, 1); }\n",
        encoding="utf-8",
    )
    (base / "configs" / "ok.json").write_text(
        '{"name": "ok", "launch_cmd": ["ti-server", "--mock"]}\n',
        encoding="utf-8",
    )


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="tiger_check_test_") as td:
        root = Path(td)
        _write_clean_fixture(root)

        # 1. Clean workspace must produce zero findings
        clean = check_workspace(root)
        assert clean == [], f"expected 0 findings on clean fixture, got: {[f.format() for f in clean]}"

        # 2. TS-L01: external crate in Cargo.lock and Cargo.toml manifest / workspace.dependencies
        lock_p = root / "Cargo.lock"
        orig_lock = lock_p.read_text(encoding="utf-8")
        lock_p.write_text(
            orig_lock + '\n[[package]]\nname = "serde"\nversion = "1.0.0"\nsource = "registry+https://github.com/rust-lang/crates.io-index"\n',
            encoding="utf-8",
        )
        rules = {f.rule for f in check_workspace(root)}
        assert "TS-L01" in rules, f"TS-L01 missed external crate: {rules}"
        lock_p.write_text(orig_lock, encoding="utf-8")

        kv_toml = root / "crates" / "ti-kv" / "Cargo.toml"
        orig_kv_toml = kv_toml.read_text(encoding="utf-8")
        kv_toml.write_text(orig_kv_toml + '[target.\'cfg(unix)\'.dependencies]\nserde = "1.0"\n', encoding="utf-8")
        assert "TS-L01" in {f.rule for f in check_workspace(root)}, "TS-L01 missed target dep"
        kv_toml.write_text(orig_kv_toml, encoding="utf-8")

        # 3. TS-L02: prose line comment, doc comment, #[doc = "..."], block comment, empty SAFETY, undocumented unsafe, SAFETY in forbid(unsafe_code), .h comments
        kv_lib = root / "crates" / "ti-kv" / "src" / "lib.rs"
        orig_kv = kv_lib.read_text(encoding="utf-8")
        for bad in (
            "// hello world\n",
            "/// doc comment\n",
            "/* block */\n",
            "// SAFETY:\n",
            '#[doc = "hidden prose"]\npub fn d() {}\n',
            "pub fn u() { unsafe { let _ = 1; } }\n",
            "pub unsafe fn ufn() {}\n",
            "pub struct X; unsafe impl Send for X {}\n",
        ):
            kv_lib.write_text(orig_kv + bad, encoding="utf-8")
            rules = {f.rule for f in check_workspace(root)}
            assert "TS-L02" in rules, f"TS-L02 missed {bad!r}: {rules}"
        # Inside-block // SAFETY: on first non-empty line is valid
        kv_lib.write_text(orig_kv + "pub fn u_ok() {\n    unsafe {\n        // SAFETY: trivial\n        let _ = 1;\n    }\n}\n", encoding="utf-8")
        assert check_workspace(root) == [], f"expected inside-block SAFETY to pass: {check_workspace(root)}"
        kv_lib.write_text(orig_kv, encoding="utf-8")

        sim_dst = root / "crates" / "ti-sim" / "tests" / "dst.rs"
        orig_sim_dst = sim_dst.read_text(encoding="utf-8")
        sim_dst.write_text(orig_sim_dst + "// SAFETY: forbidden in forbid(unsafe_code)\n", encoding="utf-8")
        assert "TS-L02" in {f.rule for f in check_workspace(root)}, "TS-L02 missed SAFETY in forbid(unsafe_code)"
        sim_dst.write_text(orig_sim_dst, encoding="utf-8")

        cuh_p = root / "crates" / "ti-cuda" / "kernels" / "helper.cuh"
        cuh_p.write_text("// prose in cuh header\n", encoding="utf-8")
        assert "TS-L02" in {f.rule for f in check_workspace(root)}, "TS-L02 missed .cuh prose"
        cuh_p.unlink()

        # 4. TS-L03: inline #[cfg(test)], compound #[cfg(all(test,...))], #[cfg_attr(test,...)], #[core::test], #[bench], tests/*/main.rs
        for bad_test in (
            "#[cfg(test)]\nmod tests { #[test] fn t() {} }\n",
            '#[cfg(all(test, target_arch = "x86_64"))]\nmod t2 {}\n',
            "#[cfg_attr(test, allow(unused))]\nfn t3() {}\n",
            "#[core::test]\nfn t4() {}\n",
            "#[bench]\nfn b1() {}\n",
        ):
            kv_lib.write_text(orig_kv + bad_test, encoding="utf-8")
            assert "TS-L03" in {f.rule for f in check_workspace(root)}, f"TS-L03 missed {bad_test!r}"
        kv_lib.write_text(orig_kv, encoding="utf-8")

        nested_test_dir = root / "crates" / "ti-sim" / "tests" / "nested"
        nested_test_dir.mkdir(parents=True, exist_ok=True)
        nested_main = nested_test_dir / "main.rs"
        nested_main.write_text("#[test]\nfn n() {}\n", encoding="utf-8")
        assert any(f.rule == "TS-L03" and "nested/main.rs" in f.path for f in check_workspace(root))
        nested_main.write_text("#![forbid(unsafe_code)]\n#[test]\nfn n() {}\n", encoding="utf-8")
        assert check_workspace(root) == []
        nested_main.unlink()
        nested_test_dir.rmdir()

        # 5. TS-L04: expanded determinism primitives, target/subtable layer DAG, unknown YAML key, examples/, workspace member sync
        for snippet in (
            "use std::collections::HashMap;\n",
            "use std::time::Instant;\nfn f() { let _ = Instant::now(); }\n",
            "use std::time::SystemTime;\n",
            "fn g() { let _ = std::thread::spawn(|| {}); }\n",
            "use std::collections::hash_map::RandomState;\n",
            "use std::collections::hash_map::DefaultHasher;\n",
            'fn e() { let _ = std::env::var("X"); }\n',
            "fn b() { let _ = std::thread::Builder::new(); }\n",
            "fn sc() { std::thread::scope(|_| {}); }\n",
            "use std::time::UNIX_EPOCH;\n",
        ):
            kv_lib.write_text(orig_kv + snippet, encoding="utf-8")
            rules = {f.rule for f in check_workspace(root)}
            assert "TS-L04" in rules, f"TS-L04 missed {snippet!r}: {rules}"
        kv_lib.write_text(orig_kv, encoding="utf-8")

        # Layer direction violations via standard, target-specific, and subtable Cargo syntax
        for bad_dep in (
            '[dependencies]\nti-cuda = { path = "../ti-cuda" }\n',
            '[target.\'cfg(target_os = "linux")\'.dependencies]\nti-cuda = { path = "../ti-cuda" }\n',
            '[dependencies.ti-cuda]\npath = "../ti-cuda"\n',
        ):
            kv_toml.write_text(orig_kv_toml + bad_dep, encoding="utf-8")
            assert "TS-L04" in {f.rule for f in check_workspace(root)}, f"TS-L04 missed layer violation via {bad_dep!r}"
        kv_toml.write_text(orig_kv_toml, encoding="utf-8")

        # Unknown YAML key detection
        layers_p = root / "tiger.layers.yaml"
        orig_layers = layers_p.read_text(encoding="utf-8")
        layers_p.write_text(orig_layers.replace("forbid_unsafe: true", "forbid_unsafe: true\n    typo_key: true"), encoding="utf-8")
        assert "TS-L04" in {f.rule for f in check_workspace(root)}, "TS-L04 missed unknown YAML key"
        layers_p.write_text(orig_layers, encoding="utf-8")

        # 6. TS-L05: hardcoded nix store path in config and scripts/
        cfg_p = root / "configs" / "ok.json"
        orig_cfg = cfg_p.read_text(encoding="utf-8")
        cfg_p.write_text('{"env": {"CUDA_HOME": "' + NIX_STORE_PREFIX + 'deadbeef-cuda"}}\n', encoding="utf-8")
        assert "TS-L05" in {f.rule for f in check_workspace(root)}, "TS-L05 missed nix store in config"
        cfg_p.write_text(orig_cfg, encoding="utf-8")

        bad_script = root / "scripts" / "bad_path.py"
        bad_script.write_text('P = "' + NIX_STORE_PREFIX + 'abc-ipmitool/bin/ipmitool"\n', encoding="utf-8")
        assert "TS-L05" in {f.rule for f in check_workspace(root)}, "TS-L05 missed nix store in scripts/"
        bad_script.unlink()

        # 7. TS-L06: sm_80+ PTX/types in .cu/.cuh, static avx512vbmi in .rs, *_SMEM_BYTES cap
        cu_p = root / "crates" / "ti-cuda" / "kernels" / "ok.cu"
        orig_cu = cu_p.read_text(encoding="utf-8")
        for bad_ptx in (
            '__device__ void bad() { asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 ..."); }\n',
            '__device__ void bad() { asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 ..."); }\n',
            '__device__ void bad() { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"); }\n',
            '__device__ void bad() { asm volatile("cp.async.bulk.tensor.1d ..."); }\n',
            '__device__ void bad() { asm volatile("fma.rn.bf16 %0, %1, %2, %3;"); }\n',
            '__device__ void bad() { asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 ..."); }\n',
            '#include <cuda_bf16.h>\n',
            '__device__ nv_bfloat16 x;\n',
            '__device__ __nv_bfloat162 y;\n',
            '__device__ void bad() { asm volatile("wgmma.mma_async.sync.aligned ..."); }\n',
        ):
            cu_p.write_text(orig_cu + bad_ptx, encoding="utf-8")
            assert "TS-L06" in {f.rule for f in check_workspace(root)}, f"TS-L06 missed {bad_ptx!r}"
        cu_p.write_text(orig_cu, encoding="utf-8")

        for bad_rs_isa in (
            '#[target_feature(enable = "avx512vbmi")]\n// SAFETY: none\npub unsafe fn v() {}\n',
            "pub fn v2() { let _ = _mm512_permutexvar_epi8; }\n",
            "pub const BAD_SMEM_BYTES: u32 = 19_488;\n",
        ):
            kv_lib.write_text(orig_kv + bad_rs_isa, encoding="utf-8")
            assert "TS-L06" in {f.rule for f in check_workspace(root)}, f"TS-L06 missed {bad_rs_isa!r}"
        kv_lib.write_text(orig_kv, encoding="utf-8")

        # 8. TS-L08: #![allow(warnings/dead_code)], unbounded mpsc::channel(), usize/isize in #[repr(C)]
        for bad_ts in (
            "#![allow(warnings)]\n",
            "#![allow(dead_code)]\n",
            "pub fn ch() { let _ = std::sync::mpsc::channel::<u32>(); }\n",
            "use std::sync::mpsc::channel;\n",
            "#[repr(C)]\npub struct BadAbi { pub len: usize }\n",
            "#[repr(C, align(8))]\n#[derive(Clone)]\npub struct BadAbi2 { pub off: isize }\n",
        ):
            kv_lib.write_text(bad_ts + orig_kv, encoding="utf-8")
            assert "TS-L08" in {f.rule for f in check_workspace(root)}, f"TS-L08 missed {bad_ts!r}"
        kv_lib.write_text(orig_kv, encoding="utf-8")

        # 9. TS-L07: stale docs, stale CI/agent dirs, unknown root *.md, raw root ledgers, invalid config JSON, missing swarm file
        for bad_file in ("PLAN.md", "CLAUDE.md", "RANDOM_NOTES.md", "ledger.jsonl", "dsv41_ledger.jsonl"):
            bp = root / bad_file
            bp.write_text("stale\n", encoding="utf-8")
            assert "TS-L07" in {f.rule for f in check_workspace(root)}, f"TS-L07 missed {bad_file}"
            bp.unlink()

        for bad_dir in (".github", ".claude", ".agents", ".skills", "docs"):
            bd = root / bad_dir
            bd.mkdir(parents=True, exist_ok=True)
            assert "TS-L07" in {f.rule for f in check_workspace(root)}, f"TS-L07 missed dir {bad_dir}"
            bd.rmdir()

        cfg_p.write_text("{broken json\n", encoding="utf-8")
        assert "TS-L07" in {f.rule for f in check_workspace(root)}, "TS-L07 missed invalid config JSON"
        cfg_p.write_text(orig_cfg, encoding="utf-8")

        # 10. Multi-model planned_crates activation, cross-model isolation, workspace sync & require_sim_dep gate
        ws_toml = root / "Cargo.toml"
        orig_ws_toml = ws_toml.read_text(encoding="utf-8")
        qwen_dir = root / "crates" / "ti-qwen4" / "src"
        qwen_dir.mkdir(parents=True, exist_ok=True)
        (qwen_dir / "lib.rs").write_text("pub fn ok() -> u32 { 1 }\n", encoding="utf-8")
        (root / "crates" / "ti-qwen4" / "Cargo.toml").write_text(
            '[package]\nname = "ti-qwen4"\nversion = "0.1.0"\n[dependencies]\nti-cuda = { path = "../ti-cuda" }\n',
            encoding="utf-8",
        )
        # Missing from workspace members must fail TS-L04
        assert any(f.rule == "TS-L04" and "members" in f.message for f in check_workspace(root))
        ws_toml.write_text(
            '[workspace]\nmembers = ["crates/ti-kv", "crates/ti-cuda", "crates/ti-qwen4", "crates/ti-sim"]\n',
            encoding="utf-8",
        )
        # Missing ti-sim wiring must fail TS-L03
        qwen_findings = check_workspace(root)
        assert any(f.rule == "TS-L03" and "ti-qwen4" in f.message for f in qwen_findings), qwen_findings
        # Cross-model dep (ti-qwen4 -> ti-ergo) must fail TS-L04
        (root / "crates" / "ti-qwen4" / "Cargo.toml").write_text(
            '[package]\nname = "ti-qwen4"\nversion = "0.1.0"\n[dependencies]\nti-ergo = { path = "../ti-ergo" }\n',
            encoding="utf-8",
        )
        assert any(f.rule == "TS-L04" and "layer violation" in f.message for f in check_workspace(root))
        # Wiring into ti-sim and depending only on engine_runtime must pass cleanly
        (root / "crates" / "ti-qwen4" / "Cargo.toml").write_text(
            '[package]\nname = "ti-qwen4"\nversion = "0.1.0"\n[dependencies]\nti-cuda = { path = "../ti-cuda" }\n',
            encoding="utf-8",
        )
        sim_toml = root / "crates" / "ti-sim" / "Cargo.toml"
        orig_sim_toml = sim_toml.read_text(encoding="utf-8")
        sim_toml.write_text(orig_sim_toml + 'ti-qwen4 = { path = "../ti-qwen4" }\n', encoding="utf-8")
        sim_dst.write_text(
            "#![forbid(unsafe_code)]\n#[test]\nfn sim_ok() { let _ = ti_qwen4::ok(); }\n",
            encoding="utf-8",
        )
        assert check_workspace(root) == [], f"expected clean multi-model crate, got: {check_workspace(root)}"
        # Dropping #![forbid(unsafe_code)] in ti-sim tests or src/bin must fail TS-L03
        sim_dst.write_text("#[test]\nfn sim_ok() { let _ = ti_qwen4::ok(); }\n", encoding="utf-8")
        assert any(f.rule == "TS-L03" and "forbid(unsafe_code)" in f.message for f in check_workspace(root))
        sim_dst.write_text(
            "#![forbid(unsafe_code)]\n#[test]\nfn sim_ok() { let _ = ti_qwen4::ok(); }\n",
            encoding="utf-8",
        )
        sim_bin_dir = root / "crates" / "ti-sim" / "src" / "bin"
        sim_bin_dir.mkdir(parents=True, exist_ok=True)
        sim_bin = sim_bin_dir / "ti_sim.rs"
        sim_bin.write_text("fn main() {}\n", encoding="utf-8")
        assert any(f.rule == "TS-L03" and "ti_sim.rs" in f.path for f in check_workspace(root))
        sim_bin.write_text("#![forbid(unsafe_code)]\nfn main() {}\n", encoding="utf-8")
        assert check_workspace(root) == [], f"expected clean ti-sim bin, got: {check_workspace(root)}"
        sim_bin.unlink()
        sim_bin_dir.rmdir()
        (root / "crates" / "ti-sim" / "src").rmdir()
        sim_dst.write_text(orig_sim_dst, encoding="utf-8")
        sim_toml.write_text(orig_sim_toml, encoding="utf-8")
        ws_toml.write_text(orig_ws_toml, encoding="utf-8")
        (qwen_dir / "lib.rs").unlink()
        (root / "crates" / "ti-qwen4" / "Cargo.toml").unlink()
        qwen_dir.rmdir()
        (root / "crates" / "ti-qwen4").rmdir()

        # 11. engine_runtime ti-moe activation & layer DAG + HashMap ban
        moe_dir = root / "crates" / "ti-moe" / "src"
        moe_dir.mkdir(parents=True, exist_ok=True)
        (moe_dir / "lib.rs").write_text("#![forbid(unsafe_code)]\npub fn moe_ok() -> u32 { 1 }\n", encoding="utf-8")
        (root / "crates" / "ti-moe" / "Cargo.toml").write_text(
            '[package]\nname = "ti-moe"\nversion = "0.1.0"\n[dependencies]\nti-kv = { path = "../ti-kv" }\n',
            encoding="utf-8",
        )
        ws_toml.write_text(
            '[workspace]\nmembers = ["crates/ti-kv", "crates/ti-cuda", "crates/ti-moe", "crates/ti-sim"]\n',
            encoding="utf-8",
        )
        assert check_workspace(root) == [], f"expected clean ti-moe crate, got: {check_workspace(root)}"
        (moe_dir / "lib.rs").write_text(
            "#![forbid(unsafe_code)]\nuse std::collections::HashMap;\npub fn bad() -> HashMap<u32, u32> { HashMap::new() }\n",
            encoding="utf-8",
        )
        assert "TS-L04" in {f.rule for f in check_workspace(root)}, "TS-L04 missed HashMap in ti-moe"
        (moe_dir / "lib.rs").unlink()
        (root / "crates" / "ti-moe" / "Cargo.toml").unlink()
        moe_dir.rmdir()
        (root / "crates" / "ti-moe").rmdir()
        ws_toml.write_text(orig_ws_toml, encoding="utf-8")

        for req_script in ("scripts/bench_common.py", "scripts/bench_qwen4.py", "scripts/eval_fidelity.py"):
            sp = root / req_script
            sp.unlink()
            assert "TS-L07" in {f.rule for f in check_workspace(root)}, f"TS-L07 missed missing {req_script}"
            sp.write_text("ok\n", encoding="utf-8")

        (root / "GOAL.md").unlink()
        rules = {f.rule for f in check_workspace(root)}
        assert "TS-L07" in rules, f"TS-L07 missed missing GOAL.md: {rules}"

    print("tiger_check self-test PASSED (TS-L01..TS-L08 + Rust/CUDA lexer + multi-model DAG/sim/TigerStyle gates)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="TigerStyle & swarm-readiness static checker for tiberius-infer")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), help="Workspace root")
    ap.add_argument("--json", action="store_true", help="Emit findings as JSON")
    ap.add_argument("--self-test", action="store_true", help="Run built-in lexer and rule self-tests")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    findings = check_workspace(Path(args.root))
    if args.json:
        print(
            json.dumps(
                {
                    "ok": len(findings) == 0,
                    "count": len(findings),
                    "findings": [f.__dict__ for f in findings],
                },
                indent=2,
            )
        )
    else:
        if not findings:
            print("tiger_check: PASS (0 findings across TS-L01..TS-L08)")
        else:
            for f in findings:
                print(f.format(), file=sys.stderr)
            by_rule: dict[str, int] = {}
            for f in findings:
                by_rule[f.rule] = by_rule.get(f.rule, 0) + 1
            summary = ", ".join(f"{k}={v}" for k, v in sorted(by_rule.items()))
            print(f"tiger_check: FAIL ({len(findings)} findings: {summary})", file=sys.stderr)

    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
