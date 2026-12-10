#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="fast"
STATIC_ONLY=0
RUN_FULL=0
RUN_FAST_RELEASE=0
RUN_GPU=0
RUN_MIRI=0
GPU_MODEL="all"
REMOTE_PLAN=0
SEEDS="${TI_SIM_SEEDS:-64}"
TICKS="${TI_SIM_TICKS:-256}"

usage() {
  cat <<'EOF'
Usage: ./scripts/verify.sh [OPTIONS]
  --fast                     Static checks + Python self-tests + cargo check/test (opt-level=2 DST, default)
  --static-only              Static checks + Python self-tests only (no cargo required)
  --fast-release             --fast + parallel fast-release build (codegen-units=64, incremental=true, lto=off) + VBMI & sm_75 PTX audit
  --full                     --fast + Cascade Lake release build (ThinLTO) + objdump VBMI + parallel sm_75 PTX/SMEM audit
  --gpu                      --full + live GPU parity (use --model to scope)
  --miri                     Run optional Miri UB check on ti-sim bounded model checking tests (requires cargo-miri)
  --model NAME               Target model for --gpu parity (default: all; e.g. hy4, dsv41, qwen4, inkling2, glm53, ergo)
  --remote-plan              Print canonical non-mutating air -> trajanus -> tiberius verification commands and exit
  --seeds N                  TI_SIM_SEEDS for deterministic simulation tests (default: 64)
  --ticks N                  TI_SIM_TICKS for deterministic simulation tests (default: 256)
  -h, --help                 Show this help
EOF
}

print_remote_plan() {
  cat <<EOF
Canonical non-mutating multi-host verification contract (never build Linux/Cargo on air):
  1. macOS air (eval & static only):
     ./scripts/verify.sh --static-only
  2. Linux builder trajanus (inner loop: --fast-release; release gate: --full):
     ./scripts/verify.sh --fast-release --seeds ${SEEDS} --ticks ${TICKS}
     ./scripts/verify.sh --full --seeds ${SEEDS} --ticks ${TICKS}
  3. GPU host tiberius (idle preflight + live parity + interleaved A->Cand->B + frontier):
     nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
     ./scripts/verify.sh --gpu --model ${GPU_MODEL} --seeds ${SEEDS}
     ./scripts/frontier.py check && ./scripts/frontier.py pareto
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fast) MODE="fast"; shift ;;
    --static-only) MODE="static-only"; STATIC_ONLY=1; shift ;;
    --fast-release) MODE="fast-release"; RUN_FAST_RELEASE=1; shift ;;
    --full) MODE="full"; RUN_FULL=1; shift ;;
    --gpu) MODE="gpu"; RUN_FULL=1; RUN_GPU=1; shift ;;
    --miri) RUN_MIRI=1; shift ;;
    --model)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --model requires a value" >&2
        exit 2
      fi
      GPU_MODEL="$2"
      shift 2
      ;;
    --remote-plan) REMOTE_PLAN=1; shift ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --ticks) TICKS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$REMOTE_PLAN" -eq 1 ]]; then
  print_remote_plan
  exit 0
fi

log_step() {
  printf '\n[verify.sh] ==> %s\n' "$1"
}

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: python3 not found on PATH" >&2
  exit 1
fi

log_step "1/6 tiger_check.py --self-test"
"$PYTHON_BIN" scripts/tiger_check.py --self-test

log_step "2/6 tiger_check.py (TS-L01..TS-L08)"
"$PYTHON_BIN" scripts/tiger_check.py

log_step "3/6 frontier.py --self-test, check & render --check"
"$PYTHON_BIN" scripts/frontier.py --self-test
"$PYTHON_BIN" scripts/frontier.py check
"$PYTHON_BIN" scripts/frontier.py render --check

log_step "4/6 bench & fidelity harness --self-test (common, hy4, dsv41, qwen4, eval_fidelity)"
"$PYTHON_BIN" scripts/bench_common.py --self-test
"$PYTHON_BIN" scripts/bench_hy4.py --self-test
"$PYTHON_BIN" scripts/bench_dsv41.py --self-test
"$PYTHON_BIN" scripts/bench_qwen4.py --self-test
"$PYTHON_BIN" scripts/eval_fidelity.py --self-test

if [[ "$STATIC_ONLY" -eq 1 ]]; then
  printf '\n[verify.sh] PASS (mode=%s)\n' "$MODE"
  exit 0
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "ERROR: cargo not found on PATH (pass --static-only on eval-only hosts)" >&2
  exit 1
fi

UNAME_S="$(uname -s)"
UNAME_M="$(uname -m)"

if [[ ("$RUN_FULL" -eq 1 || "$RUN_FAST_RELEASE" -eq 1 || "$RUN_GPU" -eq 1) && ("$UNAME_S" != "Linux" || "$UNAME_M" != "x86_64") ]]; then
  echo "ERROR: --${MODE} requires x86_64-linux for Cascade Lake VBMI & sm_75 PTX/SMEM audits (found ${UNAME_S}/${UNAME_M}; use --static-only on macOS air)" >&2
  exit 1
fi

if [[ "$UNAME_S" == "Linux" && "$UNAME_M" == "x86_64" ]]; then
  export RUSTFLAGS="${RUSTFLAGS:-"-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings"}"
else
  export RUSTFLAGS="${RUSTFLAGS:-"-D warnings"}"
fi

if [[ "$RUN_FULL" -eq 1 ]]; then
  TEST_PROFILE_FLAGS=(--release)
  TEST_PROFILE_LABEL="release"
elif [[ "$RUN_FAST_RELEASE" -eq 1 ]]; then
  TEST_PROFILE_FLAGS=(--profile fast-release)
  TEST_PROFILE_LABEL="fast-release"
else
  TEST_PROFILE_FLAGS=()
  TEST_PROFILE_LABEL="test (opt-level=2)"
fi

log_step "5/6 cargo check --workspace & test -p ti-sim [${TEST_PROFILE_LABEL}] (TI_SIM_SEEDS=$SEEDS TI_SIM_TICKS=$TICKS)"
cargo check --workspace --offline --locked
TI_SIM_SEEDS="$SEEDS" TI_SIM_TICKS="$TICKS" cargo test "${TEST_PROFILE_FLAGS[@]}" -p ti-sim --offline --locked

if [[ "$RUN_MIRI" -eq 1 ]]; then
  log_step "Optional Miri UB verification (cargo miri test -p ti-sim --test bmc --offline --locked)"
  if cargo miri --version >/dev/null 2>&1; then
    RUSTFLAGS="-D warnings" cargo miri test -p ti-sim --test bmc --offline --locked
  else
    echo "ERROR: cargo-miri is not available on this host (install nightly + miri component via rustup or a Nix rust overlay). Offline bounded model checking already passed via ti-sim bmc_dst." >&2
    exit 1
  fi
fi

if [[ "$RUN_FULL" -eq 1 || "$RUN_FAST_RELEASE" -eq 1 ]]; then
  if [[ "$RUN_FULL" -eq 1 ]]; then
    BUILD_PROFILE_FLAGS=(--release)
    BUILD_TARGET_DIR="target/release"
    log_step "6/6 full release build + Cascade Lake zero-VBMI & parallel sm_75 PTX audits"
  else
    BUILD_PROFILE_FLAGS=(--profile fast-release)
    BUILD_TARGET_DIR="target/fast-release"
    log_step "6/6 fast-release build (cgu=64, incremental=true, lto=off) + Cascade Lake zero-VBMI & parallel sm_75 PTX audits"
  fi
  if [[ "$UNAME_S" == "Linux" && "$UNAME_M" == "x86_64" ]]; then
    RUSTFLAGS="-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings" \
      cargo build "${BUILD_PROFILE_FLAGS[@]}" --offline --locked --workspace

    if ! command -v objdump >/dev/null 2>&1; then
      echo "ERROR: objdump not found on PATH for VBMI audit" >&2
      exit 1
    fi

    VBMI_PATTERN='(^|[[:space:]])(vpermb|vpermi2b|vpermt2b|vpmultishiftqb|vpcompressb|vpexpandb|vpcompressw|vpexpandw|vpshld|vpshrd)([[:space:]]|$)'
    AUDITED=0
    shopt -s nullglob
    for bin in "${BUILD_TARGET_DIR}"/ti-* "${BUILD_TARGET_DIR}"/ti_*; do
      if [[ -f "$bin" && -x "$bin" && "$bin" != *.d && "$bin" != *.rlib && "$bin" != *.so ]]; then
        echo "  auditing VBMI: $bin"
        if objdump -d "$bin" | grep -Eq "$VBMI_PATTERN"; then
          echo "ERROR: forbidden AVX-512 VBMI/VBMI2 opcode found in $bin:" >&2
          objdump -d "$bin" | grep -E "$VBMI_PATTERN" | head -n 10 >&2
          exit 1
        fi
        AUDITED=$((AUDITED + 1))
      fi
    done
    shopt -u nullglob
    if [[ "$AUDITED" -eq 0 ]]; then
      echo "ERROR: no ${BUILD_TARGET_DIR}/ti-* binaries found to audit" >&2
      exit 1
    fi
    echo "  VBMI audit PASS ($AUDITED binaries clean)"

    NVCC_BIN="$(command -v nvcc || true)"
    if [[ -z "$NVCC_BIN" && -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
      NVCC_BIN="${CUDA_HOME}/bin/nvcc"
    fi
    if [[ -n "$NVCC_BIN" ]]; then
      PTX_TMP="$(mktemp -d)"
      trap 'rm -rf "$PTX_TMP"' EXIT
      PTX_BAN='m16n8k16|m16n8k32|cp\.async|\.bf16|\.tf32|wgmma\.'
      SMEM_CAP_BYTES=17920
      CU_FILES=()
      while IFS= read -r cu; do
        [[ -n "$cu" ]] && CU_FILES+=("$cu")
      done < <(find crates -type f -name '*.cu' | LC_ALL=C sort)
      if ((${#CU_FILES[@]} == 0)); then
        echo "ERROR: no CUDA kernel sources found under crates/" >&2
        exit 1
      fi
      NVCC_PIDS=()
      PTX_OUTS=()
      for cu in "${CU_FILES[@]}"; do
        safe_name="${cu//\//_}"
        ptx_out="$PTX_TMP/${safe_name%.cu}.ptx"
        PTX_OUTS+=("$ptx_out")
        echo "  compiling sm_75 PTX (parallel): $cu"
        NVCC_FLAGS=(-O3 -arch=sm_75 --use_fast_math -ptx)
        case "$cu" in
          crates/ti-cuda/kernels/sm75_*.cu) ;;
          *) NVCC_FLAGS+=(-std=c++17) ;;
        esac
        "$NVCC_BIN" "${NVCC_FLAGS[@]}" "$cu" -o "$ptx_out" &
        NVCC_PIDS+=("$!")
      done
      for pid in "${NVCC_PIDS[@]}"; do
        wait "$pid"
      done
      PTX_AUDITED=0
      for ptx_out in "${PTX_OUTS[@]}"; do
        echo "  auditing sm_75 PTX + SMEM (<=${SMEM_CAP_BYTES} B): $(basename "$ptx_out")"
        if grep -Eq "$PTX_BAN" "$ptx_out"; then
          echo "ERROR: forbidden sm_80+ PTX opcode found in $ptx_out:" >&2
          grep -En "$PTX_BAN" "$ptx_out" | head -n 10 >&2
          exit 1
        fi
        "$PYTHON_BIN" - "$ptx_out" "$SMEM_CAP_BYTES" <<'PY'
import re
import sys
from pathlib import Path

ptx_path = Path(sys.argv[1])
cap = int(sys.argv[2])
raw_text = ptx_path.read_text(encoding="utf-8", errors="replace")
text = re.sub(r"/\*.*?\*/", "", raw_text, flags=re.DOTALL)
type_bytes = {
    "b8": 1, "u8": 1, "s8": 1, "pred": 1,
    "b16": 2, "u16": 2, "s16": 2, "f16": 2,
    "b32": 4, "u32": 4, "s32": 4, "f32": 4,
    "b64": 8, "u64": 8, "s64": 8, "f64": 8,
}
entry_re = re.compile(r"(?:^|\s)\.entry\s+([A-Za-z0-9_.$]+)")
func_re = re.compile(r"(?:^|\s)\.func(?:\s*\([^)]*\))?\s+([A-Za-z0-9_.$]+)")
shared_re = re.compile(
    r"^\s*\.shared\b(?:\s+\.align\s+\d+)?(?:\s+\.v([24]))?\s+\.([a-z0-9]+)(?:\s+\.align\s+\d+)?\s+([A-Za-z0-9_.$]+)(?:\[(\d+)\])?\s*;"
)
mangled_local_re = re.compile(r"^_ZZ(\d+)([A-Za-z0-9_]+)")

totals = {}
pending_scope = None
cur_scope = None
brace_depth = 0

for raw in text.splitlines():
    line = raw.split("//", 1)[0]
    if brace_depth == 0:
        m_e = entry_re.search(line)
        if m_e:
            pending_scope = f"entry:{m_e.group(1)}"
        else:
            m_f = func_re.search(line)
            if m_f:
                pending_scope = f"func:{m_f.group(1)}"

    if ".extern" not in line:
        m_s = shared_re.match(line)
        if m_s:
            vec = int(m_s.group(1) or "1")
            tb = type_bytes.get(m_s.group(2), 4)
            sym = m_s.group(3)
            count = int(m_s.group(4) or "1")
            nbytes = vec * tb * count
            if cur_scope is not None:
                bucket = cur_scope
            else:
                m_z = mangled_local_re.match(sym)
                if m_z:
                    klen = int(m_z.group(1))
                    kname = m_z.group(2)[:klen]
                    bucket = f"module:{kname}" if kname else f"module_sym:{sym}"
                else:
                    bucket = f"module_sym:{sym}"
            totals[bucket] = totals.get(bucket, 0) + nbytes

    opens = line.count("{")
    closes = line.count("}")
    if brace_depth == 0 and opens > 0 and pending_scope is not None:
        cur_scope = pending_scope
        totals.setdefault(cur_scope, 0)
        pending_scope = None
    brace_depth = max(0, brace_depth + opens - closes)
    if brace_depth == 0:
        cur_scope = None
        if ";" in line and opens == 0:
            pending_scope = None

bad = [(k, v) for k, v in sorted(totals.items()) if v > cap]
if bad:
    for k, v in bad:
        print(f"ERROR: {ptx_path.name} scope {k} static SMEM {v} B > {cap} B cap", file=sys.stderr)
    sys.exit(1)
PY
        PTX_AUDITED=$((PTX_AUDITED + 1))
      done
      echo "  sm_75 PTX & SMEM audit PASS ($PTX_AUDITED kernels clean)"
    else
      if [[ "$RUN_FULL" -eq 1 || "$RUN_GPU" -eq 1 || "${TI_REQUIRE_NVCC:-0}" == "1" ]]; then
        echo "ERROR: nvcc not found on PATH or CUDA_HOME/bin/nvcc (required for --full / --gpu PTX & SMEM audit)" >&2
        exit 1
      fi
      echo "  WARN: nvcc not found on PATH; skipping live PTX compile audit in --fast-release (static TS-L06 already passed)"
    fi
  else
    echo "ERROR: release VBMI/PTX audit requires x86_64-linux (found ${UNAME_S}/${UNAME_M})" >&2
    exit 1
  fi
fi

if [[ "$RUN_GPU" -eq 1 ]]; then
  log_step "GPU live parity verification (RTX 2080 Ti, model=$GPU_MODEL)"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found for --gpu mode" >&2
    exit 1
  fi
  if [[ "$GPU_MODEL" == "all" || "$GPU_MODEL" == "hy4" ]]; then
    HY4_STRATA="${TI_HY4_STRATA:-/optane-pool/models/hy4-flash/Hy4-Flash-SQ-128.strata}"
    HY4_ENGRAM="${TI_HY4_ENGRAM:-/optane-pool/models/hy4-flash/Hy4-Flash-Engram-Q8.strata}"
    HY4_ORACLE="${TI_HY4_ORACLE:-/optane-pool/hy4-oracle}"
    if [[ -x target/release/ti-hy4-parity && -f "$HY4_STRATA" && -d "$HY4_ORACLE" ]]; then
      echo "  running ti-hy4-parity --gpu"
      ./target/release/ti-hy4-parity \
        --strata "$HY4_STRATA" \
        --engram "$HY4_ENGRAM" \
        --oracle "$HY4_ORACLE" \
        --gpu
    else
      echo "ERROR: missing target/release/ti-hy4-parity, $HY4_STRATA, or $HY4_ORACLE" >&2
      exit 1
    fi
  fi
  if [[ "$GPU_MODEL" == "all" || "$GPU_MODEL" == "dsv41" ]]; then
    DSV41_GGUF="${TI_DSV41_GGUF:-/data/models/dsv41-iq2xxs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf}"
    if [[ -x target/release/ti-dsv41-parity && -f "$DSV41_GGUF" ]]; then
      echo "  running ti-dsv41-parity"
      ./target/release/ti-dsv41-parity "$DSV41_GGUF"
    else
      echo "ERROR: missing target/release/ti-dsv41-parity or $DSV41_GGUF" >&2
      exit 1
    fi
  fi
  if [[ "$GPU_MODEL" == "all" || "$GPU_MODEL" == "qwen4" ]]; then
    if [[ ! -x target/release/ti-qwen4-parity ]]; then
      echo "ERROR: missing target/release/ti-qwen4-parity" >&2
      exit 1
    fi
    QWEN4_GGUF="${TI_QWEN4_GGUF:-${TI_QFN_GGUF:-${TI_MODEL_GGUF:-}}}"
    QWEN4_REF_JSON="${TI_QWEN4_REF_JSON:-}"
    if [[ -n "$QWEN4_GGUF" && -f "$QWEN4_GGUF" ]]; then
      echo "  running ti-qwen4-parity --kernel-self-test --gguf $QWEN4_GGUF"
      QWEN4_ARGS=(--kernel-self-test --gguf "$QWEN4_GGUF")
      if [[ -n "$QWEN4_REF_JSON" ]]; then
        QWEN4_ARGS+=(--ref-json "$QWEN4_REF_JSON")
      fi
      ./target/release/ti-qwen4-parity "${QWEN4_ARGS[@]}"
    else
      echo "  running ti-qwen4-parity --kernel-self-test"
      ./target/release/ti-qwen4-parity --kernel-self-test
    fi
  fi
  if [[ "$GPU_MODEL" != "all" && "$GPU_MODEL" != "hy4" && "$GPU_MODEL" != "dsv41" && "$GPU_MODEL" != "qwen4" ]]; then
    PARITY_BIN="target/release/ti-${GPU_MODEL}-parity"
    if [[ ! -x "$PARITY_BIN" ]]; then
      echo "ERROR: missing model parity binary $PARITY_BIN for --model $GPU_MODEL" >&2
      exit 1
    fi
    echo "  running $PARITY_BIN"
    if [[ -n "${TI_MODEL_GGUF:-}" ]]; then
      "./$PARITY_BIN" --gguf "$TI_MODEL_GGUF"
    else
      "./$PARITY_BIN" --kernel-self-test
    fi
  fi
fi

printf '\n[verify.sh] PASS (mode=%s)\n' "$MODE"
