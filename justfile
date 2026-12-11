set shell := ["bash", "-euo", "pipefail", "-c"]

TI_BUILD_HOST := env("TI_BUILD_HOST", "trajanus")
TI_BUILD_DIR := env("TI_BUILD_DIR", "/tmp/tiberius-infer-verify")
TI_GPU_HOST := env("TI_GPU_HOST", "root@tiberius")
TI_GPU_DIR := env("TI_GPU_DIR", "/tmp/tiberius-infer-live")

# Show available repository tasks
_default:
    @just --list

# Static checks + parallel Python/shell self-tests only (safe on macOS air; no cargo)
verify-static:
    ./scripts/verify.sh --static-only

# Fast inner-loop check: static + self-tests + cargo check + opt-level=2 ti-sim DST
verify-fast *args:
    ./scripts/verify.sh --fast {{args}}

# Fast inner-loop optimized build (codegen-units=64, incremental=true, lto=off) + VBMI & sm_75 PTX/SMEM audit
verify-fast-release *args:
    ./scripts/verify.sh --fast-release {{args}}

# Full release gate: TI_SIM_STRESS=1 DST + ThinLTO/CGU=1 release build + VBMI + sm_75 PTX/SMEM audit
verify-full *args:
    ./scripts/verify.sh --full {{args}}

# Standalone Miri UB verification on ti-sim (bmc + miri_unsafe if present; requires cargo-miri)
verify-miri *args:
    ./scripts/verify.sh --miri {{args}}

# Fast inner-loop binary build (parallel codegen, no LTO)
build-fast:
    RUSTFLAGS="-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings" cargo build --profile fast-release --offline --locked --workspace

# Production release binary build (ThinLTO, codegen-units=1)
build-release:
    RUSTFLAGS="-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings" cargo build --release --offline --locked --workspace

# Run TigerStyle static layer & hygiene verifier (TS-L01..TS-L08)
tiger-check *args:
    python3 scripts/tiger_check.py --self-test && python3 scripts/tiger_check.py {{args}}

# Run single-source Cascade Lake VBMI & Turing sm_75 PTX/SMEM self-tests + source audit
ptx-audit *args:
    python3 scripts/ptx_audit.py --self-test && python3 scripts/ptx_audit.py --audit-sources {{args}}

# Verify FRONTIER.jsonl schema, gates, and monotonic non-regression
frontier-check *args:
    python3 scripts/frontier.py check {{args}}

# Deterministically regenerate FRONTIER.md from FRONTIER.jsonl
frontier-render *args:
    python3 scripts/frontier.py render {{args}}

# Inspect registered multi-model frontier tracks
frontier-tracks *args:
    python3 scripts/frontier.py tracks {{args}}

# Show Intelligence x Speed 2D Pareto frontier
frontier-pareto *args:
    python3 scripts/frontier.py pareto {{args}}

# Render ASCII/HTML frontier loss-curve & 2D Pareto scatter UI
frontier-curve *args:
    python3 scripts/frontier.py curve {{args}}

# Show Paradigm §6 Superhuman-style Decision Inbox (CLI or --html <path>)
frontier-inbox *args:
    python3 scripts/frontier.py inbox {{args}}

# Sync working copy to TI_BUILD_HOST (default: trajanus) and run --fast-release
remote-fast *args:
    rsync -az --delete --exclude='.git/' --exclude='.jj/' --exclude='target/' --exclude='result' --exclude='__pycache__/' --exclude='ptx_out/' ./ "{{TI_BUILD_HOST}}:{{TI_BUILD_DIR}}/"
    ssh -o BatchMode=yes "{{TI_BUILD_HOST}}" "cd '{{TI_BUILD_DIR}}' && nix develop --command ./scripts/verify.sh --fast-release {{args}}"

# Sync working copy to TI_BUILD_HOST (default: trajanus) and run --full --seeds 128
remote-full *args:
    rsync -az --delete --exclude='.git/' --exclude='.jj/' --exclude='target/' --exclude='result' --exclude='__pycache__/' --exclude='ptx_out/' ./ "{{TI_BUILD_HOST}}:{{TI_BUILD_DIR}}/"
    ssh -o BatchMode=yes "{{TI_BUILD_HOST}}" "cd '{{TI_BUILD_DIR}}' && nix develop --command ./scripts/verify.sh --full --seeds 128 {{args}}"

# Sync working copy to TI_BUILD_HOST (default: trajanus) and run standalone --miri
remote-miri *args:
    rsync -az --delete --exclude='.git/' --exclude='.jj/' --exclude='target/' --exclude='result' --exclude='__pycache__/' --exclude='ptx_out/' ./ "{{TI_BUILD_HOST}}:{{TI_BUILD_DIR}}/"
    ssh -o BatchMode=yes "{{TI_BUILD_HOST}}" "cd '{{TI_BUILD_DIR}}' && ./scripts/verify.sh --miri {{args}}"

# Preflight idle GPU on TI_GPU_HOST (default: root@tiberius), sync working copy, and run live --gpu parity
remote-gpu model="all" *args:
    ssh -o BatchMode=yes "{{TI_GPU_HOST}}" 'set -euo pipefail; read -r util vram < <(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -n1 | tr -d ","); if [ "${util:-99}" -ge 5 ] || [ "${vram:-99999}" -ge 50 ]; then echo "ERROR: GPU on {{TI_GPU_HOST}} is busy (util=${util}%, vram=${vram} MiB; need util<5%, vram<50 MiB)" >&2; exit 1; fi'
    rsync -az --delete --exclude='.git/' --exclude='.jj/' --exclude='target/' --exclude='result' --exclude='__pycache__/' --exclude='ptx_out/' ./ "{{TI_GPU_HOST}}:{{TI_GPU_DIR}}/"
    ssh -o BatchMode=yes "{{TI_GPU_HOST}}" "cd '{{TI_GPU_DIR}}' && nix develop --command ./scripts/verify.sh --gpu --model '{{model}}' {{args}}"

# Jujutsu working-copy and bookmark state
jj-status:
    jj status

# Jujutsu diff
jj-diff:
    jj diff

# Jujutsu operation log
jj-ops:
    jj op log

# Push master bookmark to origin
jj-push:
    jj git push --bookmark master

# Gate static checks, guard non-empty @, commit via jj, and advance master bookmark (macOS air / static-only)
jj-land msg:
    @if [ -z "$(jj diff --summary)" ]; then echo "ERROR: empty @ working copy; nothing to commit" >&2; exit 1; fi
    ./scripts/verify.sh --static-only
    jj commit -m "{{msg}}"
    jj bookmark move master --to @-

# Gate full x86_64-linux release verification, guard non-empty @, commit via jj, and advance master bookmark
jj-land-full msg:
    @if [ -z "$(jj diff --summary)" ]; then echo "ERROR: empty @ working copy; nothing to commit" >&2; exit 1; fi
    ./scripts/verify.sh --full --seeds 128
    jj commit -m "{{msg}}"
    jj bookmark move master --to @-
