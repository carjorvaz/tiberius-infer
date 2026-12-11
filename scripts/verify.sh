#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="fast"
EXPLICIT_MODE=0
STATIC_ONLY=0
RUN_FULL=0
RUN_FAST_RELEASE=0
RUN_GPU=0
RUN_MIRI=0
MIRI_ONLY=0
GPU_MODEL="all"
REMOTE_PLAN=0
SEEDS="${TI_SIM_SEEDS:-64}"
SEEDS_EXPLICIT=0
TICKS="${TI_SIM_TICKS:-256}"

usage() {
  cat <<'EOF'
Usage: ./scripts/verify.sh [OPTIONS]
  --fast                     Static checks + self-tests + cargo check/test (opt-level=2 DST, default)
  --static-only              Parallel static checks + Python/shell self-tests only (no cargo required)
  --fast-release             Static checks + fast-release DST & build (cgu=64, lto=off) + VBMI & sm_75 PTX/SMEM audit
  --full                     Static checks + release DST (TI_SIM_STRESS=1) + ThinLTO build + VBMI & sm_75 PTX/SMEM audit
  --gpu                      --full + live GPU parity (use --model to scope)
  --miri                     Standalone Miri UB verification on ti-sim (bmc + miri_unsafe if present); may also combine with --fast/--full
  --model NAME               Target model for --gpu parity (default: all; e.g. hy4, dsv41, qwen4, inkling2, glm53, ergo)
  --remote-plan              Print canonical non-mutating air -> trajanus -> tiberius verification commands and exit
  --seeds N                  TI_SIM_SEEDS for deterministic simulation tests (default: 64; sets TI_SIM_STRESS=1)
  --ticks N                  TI_SIM_TICKS for deterministic simulation tests (default: 256)
  -h, --help                 Show this help
EOF
}

print_remote_plan() {
  local build_host="${TI_BUILD_HOST:-trajanus}"
  local gpu_host="${TI_GPU_HOST:-root@tiberius}"
  cat <<EOF
Canonical non-mutating multi-host verification contract (never build Linux/Cargo on air):
  1. macOS air (eval & static only):
     ./scripts/verify.sh --static-only
  2. Linux builder ${build_host} (1-command dispatch via justfile or direct):
     just remote-fast                           # --fast-release --seeds ${SEEDS} --ticks ${TICKS}
     just remote-full                           # --full --seeds 128 --ticks ${TICKS}
     just remote-miri                           # standalone --miri (requires cargo-miri)
     # Direct on ${build_host}:
     ./scripts/verify.sh --fast-release --seeds ${SEEDS} --ticks ${TICKS}
     ./scripts/verify.sh --full --seeds ${SEEDS} --ticks ${TICKS}
  3. GPU host ${gpu_host} (idle preflight + live parity + interleaved A->Cand->B + frontier):
     nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
     just remote-gpu ${GPU_MODEL}               # checks idle GPU before running --gpu --model ${GPU_MODEL}
     ./scripts/frontier.py check && ./scripts/frontier.py pareto && ./scripts/frontier.py inbox
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fast) MODE="fast"; EXPLICIT_MODE=1; shift ;;
    --static-only) MODE="static-only"; EXPLICIT_MODE=1; STATIC_ONLY=1; shift ;;
    --fast-release) MODE="fast-release"; EXPLICIT_MODE=1; RUN_FAST_RELEASE=1; shift ;;
    --full) MODE="full"; EXPLICIT_MODE=1; RUN_FULL=1; shift ;;
    --gpu) MODE="gpu"; EXPLICIT_MODE=1; RUN_FULL=1; RUN_GPU=1; shift ;;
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
    --seeds)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --seeds requires a value" >&2
        exit 2
      fi
      SEEDS="$2"
      SEEDS_EXPLICIT=1
      shift 2
      ;;
    --ticks)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --ticks requires a value" >&2
        exit 2
      fi
      TICKS="$2"
      shift 2
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$REMOTE_PLAN" -eq 1 ]]; then
  print_remote_plan
  exit 0
fi

if [[ "$RUN_MIRI" -eq 1 && "$EXPLICIT_MODE" -eq 0 ]]; then
  MODE="miri"
  MIRI_ONLY=1
fi

VERIFY_TMP="$(mktemp -d)"
trap 'rm -rf "${VERIFY_TMP:-}"' EXIT

TOTAL_STEPS=0
if [[ "$MIRI_ONLY" -eq 1 ]]; then
  TOTAL_STEPS=1
else
  TOTAL_STEPS=1
  if [[ "$STATIC_ONLY" -eq 0 ]]; then
    TOTAL_STEPS=$((TOTAL_STEPS + 1))
    if [[ "$RUN_MIRI" -eq 1 ]]; then
      TOTAL_STEPS=$((TOTAL_STEPS + 1))
    fi
    if [[ "$RUN_FULL" -eq 1 || "$RUN_FAST_RELEASE" -eq 1 ]]; then
      TOTAL_STEPS=$((TOTAL_STEPS + 1))
    fi
    if [[ "$RUN_GPU" -eq 1 ]]; then
      TOTAL_STEPS=$((TOTAL_STEPS + 1))
    fi
  fi
fi

STEP_NUM=0
log_step() {
  STEP_NUM=$((STEP_NUM + 1))
  printf '\n[verify.sh] ==> %d/%d %s\n' "$STEP_NUM" "$TOTAL_STEPS" "$1"
}

run_miri_suite() {
  local targets=(--test bmc)
  if [[ -f crates/ti-sim/tests/miri_unsafe.rs ]]; then
    targets+=(--test miri_unsafe)
  fi
  log_step "Miri UB verification (cargo miri test -p ti-sim ${targets[*]} --offline --locked)"
  if ! command -v cargo >/dev/null 2>&1; then
    echo "ERROR: cargo not found on PATH" >&2
    exit 1
  fi
  if cargo miri --version >/dev/null 2>&1; then
    RUSTFLAGS="-D warnings" cargo miri test -p ti-sim "${targets[@]}" --offline --locked
  else
    echo "ERROR: cargo-miri is not available on this host (install nightly + miri component via rustup or a Nix rust overlay). Offline bounded model checking runs via ti-sim --test bmc." >&2
    exit 1
  fi
}

if [[ "$MIRI_ONLY" -eq 1 ]]; then
  run_miri_suite
  printf '\n[verify.sh] PASS (mode=%s)\n' "$MODE"
  exit 0
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: python3 not found on PATH" >&2
  exit 1
fi

run_static_parallel() {
  log_step "Static checks, TigerStyle TS-L01..TS-L08, frontier gates & self-tests (parallel)"
  local names=()
  local pids=()
  local logs=()

  launch_bg() {
    local label="$1"
    shift
    local logfile
    logfile="${VERIFY_TMP}/static_${#names[@]}.log"
    names+=("$label")
    logs+=("$logfile")
    "$@" >"$logfile" 2>&1 &
    pids+=("$!")
  }

  launch_bg "ptx_audit.py --self-test" "$PYTHON_BIN" scripts/ptx_audit.py --self-test
  launch_bg "tiger_check.py --self-test" "$PYTHON_BIN" scripts/tiger_check.py --self-test
  launch_bg "tiger_check.py (TS-L01..TS-L08)" "$PYTHON_BIN" scripts/tiger_check.py
  launch_bg "frontier.py --self-test" "$PYTHON_BIN" scripts/frontier.py --self-test
  launch_bg "frontier.py check" "$PYTHON_BIN" scripts/frontier.py check
  launch_bg "frontier.py render --check" "$PYTHON_BIN" scripts/frontier.py render --check
  launch_bg "bench_common.py --self-test" "$PYTHON_BIN" scripts/bench_common.py --self-test
  launch_bg "bench_hy4.py --self-test" "$PYTHON_BIN" scripts/bench_hy4.py --self-test
  launch_bg "bench_dsv41.py --self-test" "$PYTHON_BIN" scripts/bench_dsv41.py --self-test
  launch_bg "bench_qwen4.py --self-test" "$PYTHON_BIN" scripts/bench_qwen4.py --self-test
  launch_bg "eval_fidelity.py --self-test" "$PYTHON_BIN" scripts/eval_fidelity.py --self-test
  if command -v shellcheck >/dev/null 2>&1; then
    launch_bg "shellcheck scripts/verify.sh" shellcheck scripts/verify.sh
  fi

  local failed=0
  local i
  for ((i = 0; i < ${#pids[@]}; i++)); do
    if wait "${pids[$i]}"; then
      echo "  [OK] ${names[$i]}"
      if [[ -s "${logs[$i]}" ]]; then
        sed 's/^/       /' "${logs[$i]}"
      fi
    else
      echo "  [FAIL] ${names[$i]}" >&2
      if [[ -s "${logs[$i]}" ]]; then
        sed 's/^/       /' "${logs[$i]}" >&2
      fi
      failed=1
    fi
  done

  if [[ "$failed" -ne 0 ]]; then
    echo "ERROR: one or more static checks failed" >&2
    exit 1
  fi
}

run_static_parallel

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

SIM_STRESS="${TI_SIM_STRESS:-0}"
if [[ "$RUN_FULL" -eq 1 || "$SEEDS_EXPLICIT" -eq 1 ]]; then
  SIM_STRESS="1"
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

if [[ "$RUN_FULL" -eq 0 && "$RUN_FAST_RELEASE" -eq 0 ]]; then
  log_step "cargo check --workspace (+ gpu-self-test parity bins) & test -p ti-sim [${TEST_PROFILE_LABEL}] (TI_SIM_SEEDS=$SEEDS TI_SIM_TICKS=$TICKS TI_SIM_STRESS=$SIM_STRESS)"
  cargo check --workspace --offline --locked
  cargo check --offline --locked -p ti-hy4 --bin ti-hy4-parity --features gpu-self-test
  cargo check --offline --locked -p ti-dsv41 --bin ti-dsv41-bench --features gpu-self-test
  cargo check --offline --locked -p ti-qwen4 --bin ti-qwen4-parity --features gpu-self-test
else
  log_step "cargo test -p ti-sim [${TEST_PROFILE_LABEL}] (TI_SIM_SEEDS=$SEEDS TI_SIM_TICKS=$TICKS TI_SIM_STRESS=$SIM_STRESS)"
fi
TI_SIM_STRESS="$SIM_STRESS" TI_SIM_SEEDS="$SEEDS" TI_SIM_TICKS="$TICKS" \
  cargo test "${TEST_PROFILE_FLAGS[@]}" -p ti-sim --offline --locked

if [[ "$RUN_MIRI" -eq 1 ]]; then
  run_miri_suite
fi

if [[ "$RUN_FULL" -eq 1 || "$RUN_FAST_RELEASE" -eq 1 ]]; then
  if [[ "$RUN_FULL" -eq 1 ]]; then
    BUILD_PROFILE_FLAGS=(--release)
    BUILD_TARGET_DIR="target/release"
    log_step "full release build + parallel Cascade Lake zero-VBMI & sm_75 PTX/SMEM audits"
  else
    BUILD_PROFILE_FLAGS=(--profile fast-release)
    BUILD_TARGET_DIR="target/fast-release"
    log_step "fast-release build (cgu=64, incremental=true, lto=off) + parallel Cascade Lake zero-VBMI & sm_75 PTX/SMEM audits"
  fi
  if [[ "$UNAME_S" == "Linux" && "$UNAME_M" == "x86_64" ]]; then
    BUILD_RUSTFLAGS="-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings"
    RUSTFLAGS="$BUILD_RUSTFLAGS" cargo build "${BUILD_PROFILE_FLAGS[@]}" --offline --locked --workspace
    RUSTFLAGS="$BUILD_RUSTFLAGS" cargo build "${BUILD_PROFILE_FLAGS[@]}" --offline --locked -p ti-hy4 --bin ti-hy4-parity --features gpu-self-test
    RUSTFLAGS="$BUILD_RUSTFLAGS" cargo build "${BUILD_PROFILE_FLAGS[@]}" --offline --locked -p ti-dsv41 --bin ti-dsv41-bench --features gpu-self-test
    RUSTFLAGS="$BUILD_RUSTFLAGS" cargo build "${BUILD_PROFILE_FLAGS[@]}" --offline --locked -p ti-qwen4 --bin ti-qwen4-parity --features gpu-self-test

    if ! command -v objdump >/dev/null 2>&1; then
      echo "ERROR: objdump not found on PATH for VBMI audit" >&2
      exit 1
    fi

    "$PYTHON_BIN" scripts/ptx_audit.py --root "$ROOT" --audit-vbmi-workspace "$BUILD_TARGET_DIR"

    NVCC_BIN="$(command -v nvcc || true)"
    if [[ -z "$NVCC_BIN" && -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
      NVCC_BIN="${CUDA_HOME}/bin/nvcc"
    fi
    if [[ -n "$NVCC_BIN" ]]; then
      PTX_TMP="${VERIFY_TMP}/ptx"
      mkdir -p "$PTX_TMP"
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
      NVCC_FAIL=0
      for pid in "${NVCC_PIDS[@]}"; do
        if ! wait "$pid"; then
          NVCC_FAIL=1
        fi
      done
      if [[ "$NVCC_FAIL" -ne 0 ]]; then
        echo "ERROR: one or more nvcc sm_75 PTX compilations failed" >&2
        exit 1
      fi
      "$PYTHON_BIN" scripts/ptx_audit.py --audit-ptx "${PTX_OUTS[@]}"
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
