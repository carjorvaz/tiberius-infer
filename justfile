set shell := ["bash", "-euo", "pipefail", "-c"]

# Show available repository tasks
_default:
    @just --list

# Static checks + Python self-tests only (safe on macOS air; no cargo)
verify-static:
    ./scripts/verify.sh --static-only

# Fast inner-loop check: static + self-tests + cargo check + opt-level=2 ti-sim DST
verify-fast *args:
    ./scripts/verify.sh --fast {{args}}

# Fast inner-loop optimized build (codegen-units=64, incremental=true, lto=off) + VBMI & sm_75 PTX audit
verify-fast-release *args:
    ./scripts/verify.sh --fast-release {{args}}

# Full release gate: DST + ThinLTO/CGU=1 release build + VBMI + sm_75 PTX/SMEM audit
verify-full *args:
    ./scripts/verify.sh --full {{args}}

# Optional Miri UB verification on bounded model checking tests (requires cargo-miri)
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

# Verify FRONTIER.jsonl schema, gates, and monotonic non-regression
frontier-check *args:
    python3 scripts/frontier.py check {{args}}

# Show Intelligence x Speed 2D Pareto frontier
frontier-pareto *args:
    python3 scripts/frontier.py pareto {{args}}

# Render ASCII/HTML frontier curve
frontier-curve *args:
    python3 scripts/frontier.py curve {{args}}

# Jujutsu working-copy and bookmark state
jj-status:
    jj status

# Jujutsu diff
jj-diff:
    jj diff

# Jujutsu operation log
jj-ops:
    jj op log

# Gate static checks + frontier check, commit via jj, and advance master bookmark (macOS air / static-only; use jj-land-full on x86_64-linux before pushing)
jj-land msg:
    ./scripts/verify.sh --static-only
    ./scripts/frontier.py check
    jj commit -m "{{msg}}"
    jj bookmark move master --to @-

# Gate full x86_64-linux release verification + frontier check, commit via jj, and advance master bookmark (push with `git push origin master`)
jj-land-full msg:
    ./scripts/verify.sh --full --seeds 128
    ./scripts/frontier.py check
    jj commit -m "{{msg}}"
    jj bookmark move master --to @-
