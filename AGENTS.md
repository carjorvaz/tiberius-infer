# AGENTS.md — tiberius-infer

Operational contract for coding agents and swarms in `tiberius-infer` (`github.com/carjorvaz/tiberius-infer`, consumed as a Nix flake input by `nixos`).
Zero-dependency Rust + CUDA (`sm_75`) + AVX-512 inference engine targeting `Hy4-Flash` (220B `.strata`), `DeepSeek-V4.1-Flash` (763B GGUF + `Engram-IQ4_NL`), `Qwen3.8-Flash-Next` (`QFN`, 122B + `DFlash2`, daily driver), `Qwen4-35B-A3B`, `NemoChonk-Nano-95B-A7B-Preview` (`MXFP4` + built-in `MTP-3`), and Stage 0–2 onboarded MoE/VRAM tracks (`NemoChonk-Flash-422B`, `Amazon Ergo`, `Inkling-2-Mini`, `GLM-5.3-Flash`, `GLM-5.3`) on `tiberius` (RTX 2080 Ti 22 GiB + Xeon Gold 6246 + 156.86 GiB 5-ch DDR4 [Zone-A 127.65 GiB / Zone-B 32 GiB] + 490 GiB `/optane-pool` FSDAX).

## 1. Hard Hardware, Dependency & Repo Invariants

- **Cascade Lake-SP AVX-512 Zero-VBMI**: Target CPU has `avx512f/dq/cd/bw/vl/avx512_vnni` (`vpdpbusd`), **ZERO `avx512vbmi`/`avx512vbmi2`**, zero VEX `avxvnni`, zero BF16.
  - Required release flags: `RUSTFLAGS="-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings"`.
  - Banned x86 opcodes in every release binary (`scripts/ptx_audit.py --audit-vbmi-workspace`, `verify.sh`, `flake.nix`): `vpermb`, `vpermi2b`, `vpermt2b`, `vpmultishiftqb`, `vpcompressb`, `vpexpandb`, `vpcompressw`, `vpexpandw`, `vpshld`, `vpshrd` (plus static `avx512vbmi` attrs/intrinsics in `.rs`, `TS-L06`).
- **Turing `sm_75` PTX & Static/Dynamic SMEM**: TU102 (68 SMs, 64 KiB/SM SMEM, volatile `turing-unlock`).
  - Banned `sm_80+` PTX/types in `crates/**/*.{cu,cuh,h}` and compiled `.ptx` (`TS-L06`, `scripts/ptx_audit.py`): `m16n8k16`, `m16n8k32`, `cp.async`, `cp.async.bulk`, `.bf16`, `.tf32`, `nv_bfloat16`, `cuda_bf16.h`, `wgmma`.
  - Per-CTA shared memory cap (**`<= 17.5 KiB` / `17,920 B`**) and static PTX broadcast-WAR hazard audit (`ld.shared` -> predicated/guarded `st.shared` within the same `bar.sync` epoch) enforced by single-source [`scripts/ptx_audit.py`](scripts/ptx_audit.py) across compiled static `.shared`, `.extern .shared` dynamic-SMEM kernels, literal/computed `const *SMEM*`, `set_max_dynamic_shared_bytes`, and `.launch(..., smem, ...)` expressions.
- **Zero External Cargo Dependencies (`TS-L01`)**: `Cargo.lock` must contain workspace crates only. Never add `crates.io`, git, or out-of-workspace path dependencies.
- **Zero Hardcoded `/nix/store/` Paths (`TS-L05`)**: Applies to `crates/`, `configs/`, and `scripts/`. Discover `libcuda`, `libcublas`, `nvcc`, `ipmitool`, and `ti-server` via `PATH`, dynamic loader, or explicit env vars (`TI_SERVER_BIN`, `CUDA_HOME`).
- **Remote Compute Dispatch & Fast Inner Loop**: Never run `nix build`, `nix shell`, or `cargo` locally on macOS (`air`). Run `./scripts/verify.sh --static-only` on `air` and offload builds/DST/PTX/Miri to `trajanus` via `just remote-fast`, `just remote-full`, `just remote-miri`; ship pre-built release binaries + `ptx_out/` to idle `tiberius` in ~2s via `just remote-ship` / `just remote-gpu <model>` / `just remote-sanitizer <model>` (supports `TI_STOP_SERVICE=1` safe trap pause/resume). Use `[profile.fast-release]` (`cgu=64, incremental=true, lto=off`) and `[profile.test]` (`opt-level=2`) for inner-loop hillclimbing; reserve `[profile.release]` (`ThinLTO, cgu=1`) for peak release & Nix deploy performance.
- **Direct-to-Master Workflow & Zero Traditional CI (`TS-L07`)**: No GitHub Actions, PR CI, or external CI pipelines (`.github/` is banned). The agent thread + `./scripts/verify.sh` is the verification gate. Land directly to `master` via Jujutsu (`just jj-land "<msg>"` / `just jj-land-full "<msg>"`, then `just jj-push` / `git push origin master`).
- **"Do the Simple Thing" — Zero Distraction Scaffolding (`TS-L07`)**: Spend engineering effort on the repo environment, static gates, and verifiable loops — NEVER build custom agent orchestration, memory, compaction, skills, or cross-review scaffolding. `.skills/`, `docs/`, `.github/`, `.claude/`, `.cursor/`, `.agents/` (recursively), `CLAUDE.md`, `ledger.jsonl`, `*_ledger.jsonl`, and stray root `*.md` files outside the allowlist (`README.md`, `AGENTS.md`, `GOAL.md`, `LOOP.md`, `FRONTIER.md`) are **FORBIDDEN**.
- **Hard Watchdog & Thermal Caps**: Peak VRAM `<= 21,504 MiB` (`21.0 GiB`), peak SysRAM `<= 145.0 GiB`, Optane media `< 78 C` (`5/5 ok`), DDR4 DIMM `< 80 C`. Never disable mandatory Engram/PLE/N-gram tables (`-lm none` is forbidden).

### Host Data & Oracle Paths (`tiberius`)

| Artifact | Path / Env Override |
| --- | --- |
| Hy4-Flash `SQ-128` / `SQ-96` | `/optane-pool/models/hy4-flash/Hy4-Flash-SQ-{128,96}.strata` (`TI_HY4_STRATA`, `TI_HY4_SQ96_STRATA`) |
| Hy4-Flash Engram + Oracle | `/optane-pool/models/hy4-flash/Hy4-Flash-Engram-Q8.strata` (`TI_HY4_ENGRAM`), `/optane-pool/hy4-oracle` (`TI_HY4_ORACLE`) |
| DeepSeek-V4.1-Flash `IQ2_XXS` + Oracle | `/data/models/dsv41-iq2xxs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf` (`TI_DSV41_GGUF`), `/optane-pool/dsv41-oracle/oracle.json` |
| Qwen3.8-Flash-Next (`QFN` `IQ3_S`) + `DFlash2` | `/optane-pool/models/qwen38-gsq-rco/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (`TI_QFN_GGUF`), `/optane-pool/dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack` (`TI_QWEN4_DFLASH2_PATH`), `/optane-pool/qfn-expert-profile.bin` (`TI_QWEN4_EXPERT_PROFILE`) |
| Qwen4-35B-A3B / QFN Parity Oracle | `ti-qwen4-parity --gguf <path> --ref-json <path>`, `--kernel-self-test`, or `--check-determinism --gguf <path>` (`TI_MODEL_GGUF` / `TI_QWEN4_GGUF`) |
| NemoChonk-Nano-95B `MXFP4` + Oracle + Profile | `/optane/models/nemochonk-nano/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`TI_NEMOCHONK_GGUF`), `/optane-pool/nemochonk-oracle/oracle.json`, `/optane-pool/nemochonk-expert-profile.bin` (`TI_NEMOCHONK_EXPERT_PROFILE`) |

## 2. TigerStyle, Security & Architecture Layers

Source of truth for layer DAG and static rules (`TS-L01..TS-L08`): [`tiger.layers.yaml`](tiger.layers.yaml) + [`scripts/tiger_check.py`](scripts/tiger_check.py).

| Layer | Crates | Key Invariants |
| --- | --- | --- |
| `deterministic_core` | `ti-kv`, `ti-sched`, `ti-format`, `ti-engram` | Pure deterministic logic. Zero `HashMap`/`HashSet`, `RandomState`, `DefaultHasher`, `SystemTime`, `Instant::now`, `UNIX_EPOCH`, `std::env`, `thread::spawn`/`Builder`/`scope` in `src/` (excl. `src/bin/`). `#![forbid(unsafe_code)]` on pure-logic crates (`ti-kv`, `ti-sched`). |
| `engine_runtime` | `ti-cpu`, `ti-cuda`, `ti-moe`, `ti-roofline` | Shared kernels, 3-tier VRAM/Zone-A `_R4`/Optane-DAX policy & tables (`ti-moe`, `#![forbid(unsafe_code)]`), spec verifier core. Depends only on `deterministic_core` + `engine_runtime`. Zero `HashMap`/`HashSet`. |
| `model_engines` | `ti-hy4`, `ti-dsv41`, `ti-qwen4`, `ti-nemochonk`, `ti-ergo`, `ti-inkling2`, `ti-glm53` | Isolated per-model engines (**ZERO cross-model deps**). Must wire into `crates/ti-sim` (`require_sim_dep: true`). GPU kernel self-tests live in binary-private `src/bin/{ti_hy4_parity,ti_dsv41_bench,ti_qwen4_parity,ti_nemochonk_parity}/` submodules (compiled once with `--workspace`; 0 self-test symbols in `ti-server`). Zero `HashMap`/`HashSet`. |
| `edge_server` | `ti-server` | HTTP/SSE OpenAI/Anthropic boundary + runners. Enforced `#![forbid(unsafe_code)]` across all entrypoints. Zero self-test symbols linked. Zero `HashMap`/`HashSet`. |
| `verification` | `ti-sim` | Sole owner of automated verification (**27 suites / 32 tests**: 9 Real-Room DST + 11 exhaustive `bmc` + 9 independent pure-`f64` diff + 3 Miri `miri_unsafe`, zero polling `thread::sleep`). Enforced `#![forbid(unsafe_code)]`. |

- **Explicit Bounds & Bounded Single-Owner Actors (`TS-L08`)**: Bound every loop, queue, HTTP body/header, KV pool, and copy. Prefer lock-free single-owner actors with bounded `mpsc::sync_channel(CAP)` over `Arc<Mutex<_>>` or unbounded `mpsc::channel()` (banned across production crates incl. `src/bin/`).
- **Typestate Over Implicit Flags**: Encode valid control-plane transitions in Rust `enum`s/typestates so invalid states fail at compile time; assert preconditions/invariants/postconditions at every transition.
- **Static / Pre-Allocated Hot Paths & Fixed-Width ABI (`TS-L08`)**: Pre-allocate decode/prefill scratchpads once at startup; zero per-token heap allocation in decode steps; ban `usize`/`isize` fields in `#[repr(C)]` FFI/wire structs.
- **Fail-Explicit Parsing & Zero Warning Suppression (`TS-L08`)**: Parse untrusted input (HTTP, files, env) with explicit `Result` errors—`.unwrap()` and `panic!()` are statically banned across all production library `crates/*/src/` (excl. `src/bin/` and `ti-sim`). Ban `#[allow(warnings)]`, `#![allow(warnings)]`, `#[allow(dead_code)]`, and `#![allow(dead_code)]` (including `src/bin/`).
- **Automated Program Verification & Memory Safety**: 100% of workspace crates are statically gated in `tiger_check.py`: `#![forbid(unsafe_code)]` on `forbid_unsafe_crates: [ti-kv, ti-sched, ti-moe, ti-server, ti-sim]` and `#![deny(unsafe_op_in_unsafe_fn)]` on `src/lib.rs` of all 11 remaining crates. Isolate unavoidable FFI/CUDA/SIMD/mmap `unsafe` behind narrow safe wrappers paired with an immediately adjacent `// SAFETY: <concrete invariant>` (incl. `unsafe extern "C" fn`). Reinforce invariants with Real-Room seeded DST, exhaustive `bmc`, independent pure-`f64` differential oracles, single-source VBMI/PTX/SMEM audits (`scripts/ptx_audit.py`), and standalone Miri UB verification (`./scripts/verify.sh --miri` covering `bmc` + `miri_unsafe`).

## 3. Strict Comment & Real-Room Verification Policies

- **Zero Prose Comments (`TS-L02`)**: Narrative line (`//`), doc (`///`, `//!`, `#[doc = "..."]`), and block (`/* */`) comments are **FORBIDDEN** in `crates/**/*.{rs,cu,cuh,h}`.
  - The **ONLY** allowed comment form is a concise single-line `// SAFETY: <concrete invariant>` immediately adjacent to `unsafe` (banned inside `#![forbid(unsafe_code)]` crates). Put rationale in commit messages or `FRONTIER.jsonl` notes.
- **Zero Traditional Unit Tests & Real-Room DST Mandate (`TS-L03`)**:
  - `#[cfg(test)]`, `#[cfg_attr(test, ...)]`, `#[test]`, and `#[bench]` are **FORBIDDEN** in all production crates (`crates/ti-*` excl. `ti-sim`).
  - Inside `crates/ti-sim`, brittle ad-hoc unit tests are also **FORBIDDEN** (`TS-L03` enforces structured DST/BMC/diff/Miri harnesses in `crates/ti-sim/tests/*.rs`).
  - **Test the Real Room**: Simulate the **actual deployed production code** directly rather than separate drift-prone shadow models; explicitly isolate non-determinism boundaries (inject clocks/env/RNG/faults — never use `std::env::set_var` or wall-clock sleeps in DST); keep pure-`f64` differential oracles 100% independent of production crates; run full seed counts (`TI_SIM_STRESS=1` is enabled automatically in `--full` and whenever `--seeds` is passed).
- **Never Relax Verification**: Never loosen oracle tolerances, delete `ti-sim` seeds/assertions, raise watchdog/thermal/fidelity caps, or bypass `tiger_check.py` / `ptx_audit.py`.

## 4. Verification, Remote Dispatch, Frontier & Onboarding Commands

```bash
./scripts/verify.sh --static-only           # parallel static/self-test/frontier/shellcheck gate (safe on macOS air)
./scripts/verify.sh --fast                  # static + cargo check + opt-level=2 ti-sim DST (TI_SIM_SEEDS=64)
./scripts/verify.sh --fast-release          # static + fast-release DST & build + overlapped VBMI & cached sm_75 PTX/SMEM/WAR audit
./scripts/verify.sh --full --seeds 128      # ThinLTO cgu=1 release + TI_SIM_STRESS=1 128-seed DST + overlapped VBMI/PTX/SMEM/WAR audit
./scripts/verify.sh --miri                  # standalone Miri UB check on ti-sim (bmc + miri_unsafe; requires cargo-miri)
./scripts/verify.sh --gpu [--prebuilt] --model <name>   # live RTX 2080 Ti parity (all | hy4 | dsv41 | qwen4 | <model>)
./scripts/verify.sh --sanitizer [--model <name>]        # GPU compute-sanitizer (racecheck + memcheck) + QFN --check-determinism
./scripts/verify.sh --remote-plan           # canonical air -> trajanus -> tiberius workflow
just remote-fast | remote-full | remote-miri | remote-ship | remote-gpu <model> | remote-sanitizer <model>
just nixos-check                            # ~2s cross-repo nix eval (tiberius-infer-module-eval + swarm-harness via TI_NIXOS_DIR)
just --list                                 # verify-*, remote-*, build-*, tiger-check, ptx-audit, nixos-check, frontier-*, jj-land*, jj-push
```

```bash
./scripts/frontier.py check                 # schema, track registry, watchdog/thermal/fidelity caps, monotonic non-regression
./scripts/frontier.py render --check        # verify FRONTIER.md matches FRONTIER.jsonl
./scripts/frontier.py tracks && ./scripts/frontier.py pareto
./scripts/frontier.py curve --html /tmp/frontier.html   # interactive Loss-Curve + 2D Intelligence x Speed Pareto scatter UI
./scripts/frontier.py inbox [--next [--json] | --html /tmp/inbox.html]  # Decision Inbox CLI / single next action (`just frontier-next`) / HTML
./scripts/bench_hy4.py run --config configs/best-sq96-off.json --ledger /tmp/tiberius_hy4_ledger.jsonl
./scripts/bench_dsv41.py run --config configs/best-dsv41-off-ms4.json --ledger /tmp/tiberius_dsv41_ledger.jsonl
./scripts/bench_qwen4.py run --config configs/qfn-iq3s-dflash2.json --ledger /tmp/tiberius_qwen4_ledger.jsonl
./scripts/eval_fidelity.py --ref-logits <ref.json> --cand-logits <cand.json> --gate-track qfn-iq3s-dflash2
./scripts/bench_hy4.py ab --ledger /tmp/tiberius_hy4_ledger.jsonl --ctl-a <A> --cand <C> --ctl-b <B> --metric score
```

- **Multi-Model Offline Onboarding (Stages 0–3)**: Every new `model_engines` crate MUST clear offline **Stage 0** (pre-registered in `tiger.layers.yaml`, shared 3-tier code in `ti-moe`, `verify.sh --static-only`), **Stage 1** (`ti-sim` pure-`f64` synthetic GGUF oracle `rel_l2 <= 1e-4` + seeded DST), and **Stage 2** (`verify.sh --full --seeds 128` on `trajanus`) before **Stage 3** (`tiberius` idle preflight `util < 5%, vram < 50 MiB` + `verify.sh --gpu --model <model>` + quant fidelity + interleaved A/B + `frontier.py record --render`).

Read [`GOAL.md`](GOAL.md) for hardware rooflines, oracle tolerances, and open rungs; follow [`LOOP.md`](LOOP.md) for every optimization cycle.

## 5. Prompt Patterns ("Say the Right Words")

- **Quantitative Hillclimbing**:
  > Make `<TRACK/SUBSYSTEM>` 10x faster. Measure and redesign for optimal IO, Mem, and CPU utilization based on all historical data in `FRONTIER.jsonl` and hardware ceilings in `GOAL.md`. Verify via `./scripts/verify.sh --full --seeds 128` and interleaved A/B; record accepted or rejected results in `FRONTIER.jsonl`.
- **Differential Testing**:
  > Differentially test `<SUBSYSTEM/MODEL>` against an independent pure-`f64` / reference oracle in `crates/ti-sim` (and live `--gpu` parity) and close all gaps without relaxing tolerances.
- **TigerStyle Clean-Room Implementation / Model Onboarding**:
  > Using TigerStyle (`TS-L01..TS-L08`, zero external deps, zero prose comments, zero unit tests), implement/onboard `<CRATE>` with strict layer isolation and offline-first seeded DST + pure-`f64` differential oracles passing `./scripts/verify.sh --full --seeds 128` before touching `tiberius`.
- **Superpowered-FAR (Structural Sweeps)**:
  1. *Typesystem State Machines*: Find all implicit state machines in `<CRATE>`, encode all valid states in Rust enums/typestates, and eliminate bug categories at compile time.
  2. *Lock-Free Bounded Actors*: Find shared mutable state and lock contention in `<CRATE>` and replace them with lock-free single-owner bounded-channel actors.
  3. *Parallel Overlap*: Find sequential independent IO, PCIe DMA, CUDA stream, CPU AVX-512, Optane, or HTTP operations in `<CRATE>` and overlap them concurrently with explicit sync barriers.
  4. *E2E Component Observability*: Add zero-alloc E2E per-component telemetry in `<CRATE>` and measure every bottleneck across prefill, trunk, attention, routing, 3-tier MoE, spec draft/verify, and HTTP.
- **Long-Horizon Autonomous Persistence**:
  > I am stepping away for 8hrs, believe in yourself. Target open rungs in `GOAL.md`, hillclimb against `FRONTIER.jsonl`, verify offline with `./scripts/verify.sh --full --seeds 128` and live with interleaved A/B, record rejected trials honestly and revert them, never relax tolerances or watchdog caps, and land clean verified wins to `master`.
