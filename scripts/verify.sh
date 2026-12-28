#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VERIFY_START_EPOCH="$(date +%s)"
MODE="fast"
EXPLICIT_MODE=0
STATIC_ONLY=0
RUN_FULL=0
RUN_FAST_RELEASE=0
RUN_GPU=0
RUN_SANITIZER=0
RUN_MIRI=0
MIRI_ONLY=0
PREBUILT=0
NO_PTX_CACHE=0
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
  --fast-release             Static checks + fast-release DST & build (cgu=64, lto=off) + VBMI & cached sm_75 PTX/SMEM/WAR audit
  --full                     Static checks + release DST (TI_SIM_STRESS=1) + ThinLTO cgu=1 build + VBMI & cached sm_75 PTX/SMEM/WAR audit
  --gpu                      --full + live GPU parity (combine with --prebuilt to skip rebuild on GPU host; use --model to scope)
  --prebuilt                 With --gpu, run live GPU parity directly against shipped target/release + ptx_out without rebuilding
  --sanitizer                GPU host mode: compute-sanitizer (racecheck + memcheck) on parity self-tests + ti-qwen4-parity --check-determinism
  --no-ptx-cache             Force recompile all .cu -> ptx_out/*.ptx instead of reusing content-hashed cache
  --miri                     Standalone Miri UB verification on ti-sim (bmc + miri_unsafe if present); may also combine with --fast/--full
  --model NAME               Target model for --gpu / --sanitizer (default: all; e.g. hy4, dsv41, qwen4, inkling2, glm53, ergo, nemochonk, muse)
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
     just remote-full                           # --full --seeds 128 --ticks ${TICKS} (ThinLTO cgu=1 + cached PTX)
     just remote-miri                           # standalone --miri via fenix nightly (MIRIFLAGS unset)
     # Direct on ${build_host}:
     ./scripts/verify.sh --fast-release --seeds ${SEEDS} --ticks ${TICKS}
     ./scripts/verify.sh --full --seeds ${SEEDS} --ticks ${TICKS}
  3. GPU host ${gpu_host} (ship prebuilt binaries in ~3s + live parity / sanitizer + frontier):
     just remote-ship                           # stream target/release + ptx_out + scripts + configs from ${build_host} -> ${gpu_host}
     just remote-gpu ${GPU_MODEL}               # ship + idle preflight (or TI_STOP_SERVICE=1 safe trap) + --gpu --prebuilt
     just remote-sanitizer ${GPU_MODEL}         # ship + compute-sanitizer (racecheck/memcheck) + --check-determinism
     ./scripts/frontier.py check && ./scripts/frontier.py pareto && ./scripts/frontier.py inbox --next
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fast) MODE="fast"; EXPLICIT_MODE=1; shift ;;
    --static-only) MODE="static-only"; EXPLICIT_MODE=1; STATIC_ONLY=1; shift ;;
    --fast-release) MODE="fast-release"; EXPLICIT_MODE=1; RUN_FAST_RELEASE=1; shift ;;
    --full) MODE="full"; EXPLICIT_MODE=1; RUN_FULL=1; shift ;;
    --gpu) MODE="gpu"; EXPLICIT_MODE=1; RUN_FULL=1; RUN_GPU=1; shift ;;
    --prebuilt) PREBUILT=1; shift ;;
    --sanitizer) RUN_SANITIZER=1; shift ;;
    --no-ptx-cache) NO_PTX_CACHE=1; shift ;;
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

if [[ "$RUN_MIRI" -eq 1 && "$EXPLICIT_MODE" -eq 0 && "$RUN_SANITIZER" -eq 0 ]]; then
  MODE="miri"
  MIRI_ONLY=1
fi

SANITIZER_ONLY=0
if [[ "$RUN_SANITIZER" -eq 1 && "$EXPLICIT_MODE" -eq 0 && "$RUN_MIRI" -eq 0 ]]; then
  MODE="sanitizer"
  SANITIZER_ONLY=1
fi

GPU_PREBUILT_ONLY=0
if [[ "$RUN_GPU" -eq 1 && "$PREBUILT" -eq 1 ]]; then
  RUN_FULL=0
  GPU_PREBUILT_ONLY=1
  MODE="gpu-prebuilt"
fi

VERIFY_TMP="$(mktemp -d)"
trap 'rm -rf "${VERIFY_TMP:-}"' EXIT

TOTAL_STEPS=0
if [[ "$MIRI_ONLY" -eq 1 ]]; then
  TOTAL_STEPS=1
elif [[ "$SANITIZER_ONLY" -eq 1 ]]; then
  TOTAL_STEPS=1
elif [[ "$GPU_PREBUILT_ONLY" -eq 1 ]]; then
  TOTAL_STEPS=1
  if [[ "$RUN_SANITIZER" -eq 1 ]]; then
    TOTAL_STEPS=$((TOTAL_STEPS + 1))
  fi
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
    if [[ "$RUN_SANITIZER" -eq 1 ]]; then
      TOTAL_STEPS=$((TOTAL_STEPS + 1))
    fi
  fi
fi

STEP_NUM=0
log_step() {
  STEP_NUM=$((STEP_NUM + 1))
  printf '\n[verify.sh] ==> %d/%d %s\n' "$STEP_NUM" "$TOTAL_STEPS" "$1"
}

sha256_hex() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 | awk '{print $1}'
  else
    "$PYTHON_BIN" -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())'
  fi
}

run_miri_suite() {
  local t0
  t0="$(date +%s)"
  local target_names=(bmc)
  local targets=(--test bmc)
  if [[ -f crates/ti-sim/tests/miri_unsafe.rs ]]; then
    target_names+=(miri_unsafe)
    targets+=(--test miri_unsafe)
  fi
  log_step "Miri UB verification (parallel across cores: cargo miri test -p ti-sim ${targets[*]} --offline --locked)"
  if ! command -v cargo >/dev/null 2>&1; then
    echo "ERROR: cargo not found on PATH" >&2
    exit 1
  fi
  if ! cargo miri --version >/dev/null 2>&1; then
    echo "ERROR: cargo-miri is not available on this host (install nightly + miri component via rustup or fenix Nix overlay, or run 'just remote-miri'). Offline bounded model checking runs via ti-sim --test bmc." >&2
    exit 1
  fi

  env -u MIRIFLAGS RUSTFLAGS="-D warnings" cargo miri test -p ti-sim "${targets[@]}" --offline --locked --no-run

  local labels=()
  local pids=()
  local logs=()
  local t tfile tname logfile
  for t in "${target_names[@]}"; do
    tfile="crates/ti-sim/tests/${t}.rs"
    while IFS= read -r tname; do
      [[ -n "$tname" ]] || continue
      logfile="${VERIFY_TMP}/miri_${t}_${tname}.log"
      labels+=("${t}::${tname}")
      logs+=("$logfile")
      env -u MIRIFLAGS RUSTFLAGS="-D warnings" \
        cargo miri test -p ti-sim --test "$t" --offline --locked -- --exact "$tname" --test-threads=1 \
        >"$logfile" 2>&1 &
      pids+=("$!")
    done < <(awk '/^fn [A-Za-z0-9_]+\(/ { name=$2; sub(/\(.*/, "", name); print name }' "$tfile")
  done

  if ((${#pids[@]} == 0)); then
    echo "ERROR: no Miri tests discovered in ${target_names[*]}" >&2
    exit 1
  fi

  local failed=0
  local i
  for ((i = 0; i < ${#pids[@]}; i++)); do
    if wait "${pids[$i]}"; then
      echo "  [OK] miri ${labels[$i]}"
    else
      echo "  [FAIL] miri ${labels[$i]}" >&2
      if [[ -s "${logs[$i]}" ]]; then
        sed 's/^/       /' "${logs[$i]}" >&2
      fi
      failed=1
    fi
  done

  if [[ "$failed" -ne 0 ]]; then
    echo "ERROR: one or more Miri UB tests failed" >&2
    exit 1
  fi
  printf '[verify.sh] [timing] miri=%ds (%d tests parallel)\n' "$(( $(date +%s) - t0 ))" "${#pids[@]}"
}

run_gpu_parity() {
  local t0
  t0="$(date +%s)"
  log_step "GPU live parity verification (RTX 2080 Ti, model=$GPU_MODEL)"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found for --gpu mode" >&2
    exit 1
  fi
  if [[ -z "${TI_PTX_DIR:-}" && -d "$ROOT/ptx_out" ]]; then
    export TI_PTX_DIR="$ROOT/ptx_out"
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
    if [[ ! -x target/release/ti-dsv41-bench ]]; then
      echo "ERROR: missing target/release/ti-dsv41-bench" >&2
      exit 1
    fi
    echo "  running ti-dsv41-bench --kernel-self-test"
    ./target/release/ti-dsv41-bench --kernel-self-test
    DSV41_PARITY_GGUF="${TI_DSV41_PARITY_GGUF:-}"
    if [[ -n "$DSV41_PARITY_GGUF" ]]; then
      if [[ -x target/release/ti-dsv41-parity && -f "$DSV41_PARITY_GGUF" ]]; then
        echo "  running ti-dsv41-parity $DSV41_PARITY_GGUF"
        ./target/release/ti-dsv41-parity "$DSV41_PARITY_GGUF"
      else
        echo "ERROR: missing target/release/ti-dsv41-parity or $DSV41_PARITY_GGUF" >&2
        exit 1
      fi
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
  if [[ "$GPU_MODEL" == "nemochonk" ]]; then
    if [[ ! -x target/release/ti-nemochonk-parity ]]; then
      echo "ERROR: missing target/release/ti-nemochonk-parity" >&2
      exit 1
    fi
    NC_GGUF="${TI_NEMOCHONK_GGUF:-${TI_MODEL_GGUF:-/optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}}"
    NC_REF_JSON="${TI_NEMOCHONK_REF_JSON:-/optane-pool/nemochonk-oracle/oracle.json}"
    if [[ -n "$NC_GGUF" && -f "$NC_GGUF" ]]; then
      echo "  running ti-nemochonk-parity --kernel-self-test --gguf $NC_GGUF"
      NC_ARGS=(--kernel-self-test --gguf "$NC_GGUF")
      if [[ -n "$NC_REF_JSON" && -f "$NC_REF_JSON" ]]; then
        NC_ARGS+=(--ref-json "$NC_REF_JSON")
      fi
      ./target/release/ti-nemochonk-parity "${NC_ARGS[@]}"
    else
      echo "  running ti-nemochonk-parity --kernel-self-test"
      ./target/release/ti-nemochonk-parity --kernel-self-test
    fi
  fi
  if [[ "$GPU_MODEL" == "muse" ]]; then
    if [[ ! -x target/release/ti-muse-parity ]]; then
      echo "ERROR: missing target/release/ti-muse-parity" >&2
      exit 1
    fi
    MUSE_GGUF="${TI_MUSE_GGUF:-${TI_MODEL_GGUF:-/optane/models/muse-glimmer-30b/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}}"
    MUSE_DFLASH2="${TI_MUSE_DFLASH2_GGUF:-/optane/models/muse-glimmer-30b/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf}"
    MUSE_REF_JSON="${TI_MUSE_REF_JSON:-/optane-pool/muse-oracle/oracle.json}"
    if [[ -n "$MUSE_GGUF" && -f "$MUSE_GGUF" ]]; then
      echo "  running ti-muse-parity --kernel-self-test --gguf $MUSE_GGUF"
      MUSE_ARGS=(--kernel-self-test --gguf "$MUSE_GGUF")
      if [[ -n "$MUSE_DFLASH2" && -f "$MUSE_DFLASH2" ]]; then
        MUSE_ARGS+=(--dflash2-gguf "$MUSE_DFLASH2")
      fi
      if [[ -n "$MUSE_REF_JSON" && -f "$MUSE_REF_JSON" ]]; then
        MUSE_ARGS+=(--ref-json "$MUSE_REF_JSON")
      fi
      ./target/release/ti-muse-parity "${MUSE_ARGS[@]}"
    else
      echo "  running ti-muse-parity --kernel-self-test"
      ./target/release/ti-muse-parity --kernel-self-test
    fi
  fi
  if [[ "$GPU_MODEL" != "all" && "$GPU_MODEL" != "hy4" && "$GPU_MODEL" != "dsv41" && "$GPU_MODEL" != "qwen4" && "$GPU_MODEL" != "nemochonk" && "$GPU_MODEL" != "muse" ]]; then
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
  printf '[verify.sh] [timing] gpu_parity=%ds\n' "$(( $(date +%s) - t0 ))"
}

run_sanitizer_suite() {
  local t0
  t0="$(date +%s)"
  log_step "GPU compute-sanitizer (racecheck + memcheck) & QFN bit-exact determinism gate (model=$GPU_MODEL)"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found for --sanitizer mode" >&2
    exit 1
  fi
  local cs_bin="${TI_COMPUTE_SANITIZER:-}"
  if [[ -z "$cs_bin" ]]; then
    cs_bin="$(command -v compute-sanitizer || true)"
  fi
  if [[ -z "$cs_bin" && -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/compute-sanitizer" ]]; then
    cs_bin="${CUDA_HOME}/bin/compute-sanitizer"
  fi
  if [[ -z "$cs_bin" || ! -x "$cs_bin" ]]; then
    echo "ERROR: compute-sanitizer not found on PATH, TI_COMPUTE_SANITIZER, or CUDA_HOME/bin/compute-sanitizer" >&2
    exit 1
  fi
  if [[ -z "${TI_PTX_DIR:-}" && -d "$ROOT/ptx_out" ]]; then
    export TI_PTX_DIR="$ROOT/ptx_out"
  fi

  run_cs_pair() {
    local label="$1"
    shift
    echo "  [racecheck] $label"
    "$cs_bin" --tool racecheck --error-exitcode 1 "$@"
    echo "  [memcheck]  $label"
    "$cs_bin" --tool memcheck --error-exitcode 1 "$@"
  }

  local ran_any=0
  if [[ "$GPU_MODEL" == "all" || "$GPU_MODEL" == "qwen4" ]]; then
    if [[ ! -x target/release/ti-qwen4-parity ]]; then
      echo "ERROR: missing target/release/ti-qwen4-parity" >&2
      exit 1
    fi
    run_cs_pair "ti-qwen4-parity --kernel-self-test" ./target/release/ti-qwen4-parity --kernel-self-test
    local qwen4_gguf="${TI_QWEN4_GGUF:-${TI_QFN_GGUF:-${TI_MODEL_GGUF:-/optane-pool/models/qwen38-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf}}}"
    if [[ ! -f "$qwen4_gguf" ]]; then
      echo "ERROR: missing QFN GGUF for --check-determinism: $qwen4_gguf (set TI_QFN_GGUF or TI_QWEN4_GGUF)" >&2
      exit 1
    fi
    local det_args=(--check-determinism --gguf "$qwen4_gguf")
    if [[ -n "${TI_QWEN4_DET_TOKENS:-}" ]]; then
      det_args+=(--end "$TI_QWEN4_DET_TOKENS")
    fi
    echo "  [determinism] ti-qwen4-parity ${det_args[*]}"
    ./target/release/ti-qwen4-parity "${det_args[@]}"
    ran_any=1
  fi

  if [[ "$GPU_MODEL" == "all" || "$GPU_MODEL" == "dsv41" ]]; then
    if [[ ! -x target/release/ti-dsv41-bench ]]; then
      echo "ERROR: missing target/release/ti-dsv41-bench" >&2
      exit 1
    fi
    run_cs_pair "ti-dsv41-bench --kernel-self-test" ./target/release/ti-dsv41-bench --kernel-self-test
    ran_any=1
  fi

  if [[ "$GPU_MODEL" == "all" || "$GPU_MODEL" == "inkling2" ]]; then
    if [[ ! -x target/release/ti-inkling2-parity ]]; then
      echo "ERROR: missing target/release/ti-inkling2-parity" >&2
      exit 1
    fi
    run_cs_pair "ti-inkling2-parity --kernel-self-test" ./target/release/ti-inkling2-parity --kernel-self-test
    ran_any=1
  fi

  if [[ "$GPU_MODEL" == "all" || "$GPU_MODEL" == "glm53" ]]; then
    if [[ ! -x target/release/ti-glm53-parity ]]; then
      echo "ERROR: missing target/release/ti-glm53-parity" >&2
      exit 1
    fi
    run_cs_pair "ti-glm53-parity --kernel-self-test" ./target/release/ti-glm53-parity --kernel-self-test
    ran_any=1
  fi

  if [[ "$GPU_MODEL" == "nemochonk" ]]; then
    if [[ ! -x target/release/ti-nemochonk-parity ]]; then
      echo "ERROR: missing target/release/ti-nemochonk-parity" >&2
      exit 1
    fi
    run_cs_pair "ti-nemochonk-parity --kernel-self-test" ./target/release/ti-nemochonk-parity --kernel-self-test
    ran_any=1
  fi

  if [[ "$GPU_MODEL" == "muse" ]]; then
    if [[ ! -x target/release/ti-muse-parity ]]; then
      echo "ERROR: missing target/release/ti-muse-parity" >&2
      exit 1
    fi
    run_cs_pair "ti-muse-parity --kernel-self-test" ./target/release/ti-muse-parity --kernel-self-test
    ran_any=1
  fi

  if [[ "$ran_any" -eq 0 ]]; then
    echo "ERROR: --sanitizer supports --model all|qwen4|dsv41|inkling2|glm53|nemochonk|muse (got: $GPU_MODEL)" >&2
    exit 1
  fi
  printf '[verify.sh] [timing] sanitizer=%ds\n' "$(( $(date +%s) - t0 ))"
}

if [[ "$MIRI_ONLY" -eq 1 ]]; then
  run_miri_suite
  printf '\n[verify.sh] PASS (mode=%s, total=%ds)\n' "$MODE" "$(( $(date +%s) - VERIFY_START_EPOCH ))"
  exit 0
fi

if [[ "$SANITIZER_ONLY" -eq 1 ]]; then
  run_sanitizer_suite
  printf '\n[verify.sh] PASS (mode=%s, total=%ds)\n' "$MODE" "$(( $(date +%s) - VERIFY_START_EPOCH ))"
  exit 0
fi

if [[ "$GPU_PREBUILT_ONLY" -eq 1 ]]; then
  run_gpu_parity
  if [[ "$RUN_SANITIZER" -eq 1 ]]; then
    run_sanitizer_suite
  fi
  printf '\n[verify.sh] PASS (mode=%s, total=%ds)\n' "$MODE" "$(( $(date +%s) - VERIFY_START_EPOCH ))"
  exit 0
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: python3 not found on PATH" >&2
  exit 1
fi

run_static_parallel() {
  local t0
  t0="$(date +%s)"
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
  launch_bg "bench_glm53.py --self-test" "$PYTHON_BIN" scripts/bench_glm53.py --self-test
  launch_bg "bench_nemochonk.py --self-test" "$PYTHON_BIN" scripts/bench_nemochonk.py --self-test
  launch_bg "bench_muse.py --self-test" "$PYTHON_BIN" scripts/bench_muse.py --self-test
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
  printf '[verify.sh] [timing] static=%ds\n' "$(( $(date +%s) - t0 ))"
}

run_ptx_compile_and_audit() {
  local t0
  t0="$(date +%s)"
  local nvcc_bin
  nvcc_bin="$(command -v nvcc || true)"
  if [[ -z "$nvcc_bin" && -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
    nvcc_bin="${CUDA_HOME}/bin/nvcc"
  fi
  if [[ -z "$nvcc_bin" ]]; then
    if [[ "$RUN_FULL" -eq 1 || "$RUN_GPU" -eq 1 || "${TI_REQUIRE_NVCC:-0}" == "1" ]]; then
      echo "ERROR: nvcc not found on PATH or CUDA_HOME/bin/nvcc (required for --full / --gpu PTX & SMEM audit)" >&2
      return 1
    fi
    echo "  WARN: nvcc not found on PATH; skipping live PTX compile audit in --fast-release (static TS-L06 already passed)"
    printf '0\n' > "${VERIFY_TMP}/ptx_elapsed.txt"
    return 0
  fi

  local ptx_dir="${TI_PTX_CACHE_DIR:-$ROOT/ptx_out}"
  mkdir -p "$ptx_dir"
  local cu_files=()
  local cu
  while IFS= read -r cu; do
    [[ -n "$cu" ]] && cu_files+=("$cu")
  done < <(find crates -type f -name '*.cu' | LC_ALL=C sort)
  if ((${#cu_files[@]} == 0)); then
    echo "ERROR: no CUDA kernel sources found under crates/" >&2
    return 1
  fi

  local nvcc_ver
  nvcc_ver="$("$nvcc_bin" --version 2>&1)"
  local nvcc_pids=()
  local ptx_outs=()
  local seen_bases=":"
  local cache_hits=0
  local cache_misses=0
  local base ptx_file hash_file cu_hash cu_dir hdr
  for cu in "${cu_files[@]}"; do
    base="$(basename "$cu" .cu)"
    if [[ "$seen_bases" == *":${base}:"* ]]; then
      echo "ERROR: duplicate CUDA kernel basename: $cu ($base.ptx)" >&2
      return 1
    fi
    seen_bases="${seen_bases}${base}:"
    ptx_file="${ptx_dir}/${base}.ptx"
    hash_file="${ptx_dir}/${base}.sha256"
    ptx_outs+=("$ptx_file")

    local nvcc_flags=(-O3 -arch=sm_75 --use_fast_math -ptx)
    case "$cu" in
      crates/ti-cuda/kernels/sm75_*.cu) ;;
      *) nvcc_flags+=(-std=c++17) ;;
    esac

    cu_dir="$(dirname "$cu")"
    cu_hash="$({
      printf 'NVCC\n%s\nFLAGS\n%s\nCU\n%s\n' "$nvcc_ver" "${nvcc_flags[*]}" "$cu"
      cat "$cu"
      while IFS= read -r hdr; do
        [[ -n "$hdr" ]] || continue
        printf '\nHDR\n%s\n%s\n' "$hdr" "$(wc -c < "$hdr")"
        cat "$hdr"
      done < <(find "$cu_dir" -type f \( -name '*.cuh' -o -name '*.h' \) | LC_ALL=C sort)
    } | sha256_hex)"
    if [[ "$NO_PTX_CACHE" -eq 0 && -s "$ptx_file" && -f "$hash_file" && "$(cat "$hash_file")" == "$cu_hash" ]]; then
      cache_hits=$((cache_hits + 1))
    else
      cache_misses=$((cache_misses + 1))
      echo "  compiling sm_75 PTX (parallel): $cu -> ${ptx_file}"
      (
        tmp_ptx="${ptx_file}.tmp.${base}.$$"
        trap 'rm -f "$tmp_ptx"' EXIT
        "$nvcc_bin" "${nvcc_flags[@]}" "$cu" -o "$tmp_ptx"
        mv -f "$tmp_ptx" "$ptx_file"
        printf '%s\n' "$cu_hash" > "$hash_file"
        trap - EXIT
      ) &
      nvcc_pids+=("$!")
    fi
  done

  local nvcc_fail=0
  local pid
  for pid in "${nvcc_pids[@]}"; do
    if ! wait "$pid"; then
      nvcc_fail=1
    fi
  done
  if [[ "$nvcc_fail" -ne 0 ]]; then
    echo "ERROR: one or more nvcc sm_75 PTX compilations failed" >&2
    return 1
  fi
  echo "  PTX cache: ${cache_hits} hit(s), ${cache_misses} compiled (${#ptx_outs[@]} total in ${ptx_dir})"
  "$PYTHON_BIN" scripts/ptx_audit.py --audit-ptx "${ptx_outs[@]}"
  printf '%d\n' "$(( $(date +%s) - t0 ))" > "${VERIFY_TMP}/ptx_elapsed.txt"
}

run_ptxgen_audit() {
  local target_dir="$1"
  local tune_bin="${target_dir}/ti-ptxgen-tune"
  if [[ ! -x "$tune_bin" ]]; then
    return 0
  fi
  local ptx_root="${TI_PTX_CACHE_DIR:-$ROOT/ptx_out}"
  local gen_dir="${ptx_root}/gen"
  mkdir -p "$gen_dir"
  rm -f "${gen_dir}"/*.ptx
  if ! "$tune_bin" --dump-ptx "$gen_dir"; then
    echo "ERROR: ti-ptxgen-tune --dump-ptx ${gen_dir} failed" >&2
    return 1
  fi
  local gen_files=()
  local gp
  while IFS= read -r gp; do
    [[ -n "$gp" ]] && gen_files+=("$gp")
  done < <(find "$gen_dir" -maxdepth 1 -type f -name '*.ptx' | LC_ALL=C sort)
  if ((${#gen_files[@]} == 0)); then
    echo "ERROR: ti-ptxgen-tune --dump-ptx emitted 0 .ptx files in ${gen_dir}" >&2
    return 1
  fi
  "$PYTHON_BIN" scripts/ptx_audit.py --audit-ptx "${gen_files[@]}" || return 1
  local ptxas_bin=""
  if command -v ptxas >/dev/null 2>&1; then
    ptxas_bin="$(command -v ptxas)"
  elif [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/ptxas" ]]; then
    ptxas_bin="${CUDA_HOME}/bin/ptxas"
  fi
  if [[ -n "$ptxas_bin" ]]; then
    "$PYTHON_BIN" scripts/ptx_audit.py --audit-spills "${gen_files[@]}" || return 1
    local cuobjdump_bin=""
    if command -v cuobjdump >/dev/null 2>&1; then
      cuobjdump_bin="$(command -v cuobjdump)"
    elif [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/cuobjdump" ]]; then
      cuobjdump_bin="${CUDA_HOME}/bin/cuobjdump"
    fi
    if [[ -n "$cuobjdump_bin" ]]; then
      "$PYTHON_BIN" scripts/ptx_audit.py --audit-sass-ur "${gen_files[@]}" || return 1
    else
      echo "  WARN: cuobjdump not found on PATH or CUDA_HOME/bin; skipping --audit-sass-ur on ti-ptxgen PTX (--audit-ptx & --audit-spills PASSED)"
    fi
  elif [[ "$RUN_FULL" -eq 1 ]]; then
    echo "ERROR: ptxas not found on PATH or CUDA_HOME/bin for --full ti-ptxgen spill audit" >&2
    return 1
  fi
  return 0
}

run_static_parallel

if [[ "$STATIC_ONLY" -eq 1 ]]; then
  printf '\n[verify.sh] PASS (mode=%s, total=%ds)\n' "$MODE" "$(( $(date +%s) - VERIFY_START_EPOCH ))"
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

T_SIM_START="$(date +%s)"
if [[ "$RUN_FULL" -eq 0 && "$RUN_FAST_RELEASE" -eq 0 ]]; then
  log_step "cargo check --workspace & test -p ti-sim [${TEST_PROFILE_LABEL}] (TI_SIM_SEEDS=$SEEDS TI_SIM_TICKS=$TICKS TI_SIM_STRESS=$SIM_STRESS)"
  cargo check --workspace --offline --locked
else
  log_step "cargo test -p ti-sim [${TEST_PROFILE_LABEL}] (TI_SIM_SEEDS=$SEEDS TI_SIM_TICKS=$TICKS TI_SIM_STRESS=$SIM_STRESS)"
fi
TI_SIM_STRESS="$SIM_STRESS" TI_SIM_SEEDS="$SEEDS" TI_SIM_TICKS="$TICKS" \
  cargo test "${TEST_PROFILE_FLAGS[@]}" -p ti-sim --offline --locked
printf '[verify.sh] [timing] ti_sim=%ds\n' "$(( $(date +%s) - T_SIM_START ))"

if [[ "$RUN_MIRI" -eq 1 ]]; then
  run_miri_suite
fi

if [[ "$RUN_FULL" -eq 1 || "$RUN_FAST_RELEASE" -eq 1 ]]; then
  if [[ "$RUN_FULL" -eq 1 ]]; then
    BUILD_PROFILE_FLAGS=(--release)
    BUILD_TARGET_DIR="target/release"
    log_step "full release build (ThinLTO cgu=1) + overlapped Cascade Lake zero-VBMI & cached sm_75 PTX/SMEM/WAR audits"
  else
    BUILD_PROFILE_FLAGS=(--profile fast-release)
    BUILD_TARGET_DIR="target/fast-release"
    log_step "fast-release build (cgu=64, incremental=true, lto=off) + overlapped Cascade Lake zero-VBMI & cached sm_75 PTX/SMEM/WAR audits"
  fi
  if [[ "$UNAME_S" == "Linux" && "$UNAME_M" == "x86_64" ]]; then
    if ! command -v objdump >/dev/null 2>&1; then
      echo "ERROR: objdump not found on PATH for VBMI audit" >&2
      exit 1
    fi

    PTX_LOG="${VERIFY_TMP}/ptx_audit.log"
    run_ptx_compile_and_audit >"$PTX_LOG" 2>&1 &
    PTX_BG_PID="$!"

    T_BUILD_START="$(date +%s)"
    BUILD_RUSTFLAGS="-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings"
    RUST_BUILD_FAIL=0
    if ! RUSTFLAGS="$BUILD_RUSTFLAGS" cargo build "${BUILD_PROFILE_FLAGS[@]}" --offline --locked --workspace; then
      RUST_BUILD_FAIL=1
    fi
    T_BUILD_ELAPSED="$(( $(date +%s) - T_BUILD_START ))"

    VBMI_FAIL=0
    T_VBMI_ELAPSED=0
    PTXGEN_FAIL=0
    T_PTXGEN_ELAPSED=0
    if [[ "$RUST_BUILD_FAIL" -eq 0 ]]; then
      T_VBMI_START="$(date +%s)"
      if ! "$PYTHON_BIN" scripts/ptx_audit.py --root "$ROOT" --audit-vbmi-workspace "$BUILD_TARGET_DIR"; then
        VBMI_FAIL=1
      fi
      T_VBMI_ELAPSED="$(( $(date +%s) - T_VBMI_START ))"
      T_PTXGEN_START="$(date +%s)"
      if ! run_ptxgen_audit "$BUILD_TARGET_DIR"; then
        PTXGEN_FAIL=1
      fi
      T_PTXGEN_ELAPSED="$(( $(date +%s) - T_PTXGEN_START ))"
    fi

    PTX_FAIL=0
    if ! wait "$PTX_BG_PID"; then
      PTX_FAIL=1
    fi
    if [[ -s "$PTX_LOG" ]]; then
      cat "$PTX_LOG"
    fi
    PTX_ELAPSED="0"
    if [[ -f "${VERIFY_TMP}/ptx_elapsed.txt" ]]; then
      PTX_ELAPSED="$(cat "${VERIFY_TMP}/ptx_elapsed.txt")"
    fi

    printf '[verify.sh] [timing] build=%ds vbmi_audit=%ds ptxgen_audit=%ds ptx_bg=%ds\n' "$T_BUILD_ELAPSED" "$T_VBMI_ELAPSED" "$T_PTXGEN_ELAPSED" "$PTX_ELAPSED"
    if [[ "$RUST_BUILD_FAIL" -ne 0 || "$VBMI_FAIL" -ne 0 || "$PTXGEN_FAIL" -ne 0 || "$PTX_FAIL" -ne 0 ]]; then
      exit 1
    fi
  else
    echo "ERROR: release VBMI/PTX audit requires x86_64-linux (found ${UNAME_S}/${UNAME_M})" >&2
    exit 1
  fi
fi

if [[ "$RUN_GPU" -eq 1 ]]; then
  run_gpu_parity
fi

if [[ "$RUN_SANITIZER" -eq 1 ]]; then
  run_sanitizer_suite
fi

printf '\n[verify.sh] PASS (mode=%s, total=%ds)\n' "$MODE" "$(( $(date +%s) - VERIFY_START_EPOCH ))"
