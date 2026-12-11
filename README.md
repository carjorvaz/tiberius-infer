# tiberius-infer

Zero-dependency Rust, CUDA (`sm_75` PTX), and AVX-512 inference engine written for a single home server: a modded 22 GiB RTX 2080 Ti (Turing), a Xeon Gold 6246 (Cascade Lake-SP, AVX-512 VNNI without VBMI), 156 GiB of 5-channel DDR4, and an Optane PMEM FSDAX pool.

`ti-server` exposes OpenAI (`/v1/chat/completions`, `/v1/models`) and Anthropic (`/v1/messages`) HTTP/SSE endpoints with multi-slot prefix caching, elastic int8 KV, and speculative decoding.

## Models

- `ti-qwen4`: Qwen3.8-Flash-Next (122B IQ3_S + DFlash2, current daily driver) and Qwen4-35B-A3B (IQ3_S + DFlash2/MTP)
- `ti-hy4`: Hy4-Flash 220B (`.strata` SQ-128 / SQ-96 + Optane Engram + Dragonfly2)
- `ti-dsv41`: DeepSeek-V4.1-Flash 763B (GGUF IQ2_XXS + Optane Engram + DSpark)
- `ti-ergo`, `ti-inkling2`, `ti-glm53`: Stage 0–2 onboarded MoE/VRAM engines (offline DST/BMC/diff + `sm_75` PTX)

## Layout

- `crates/ti-{format,kv,sched,engram}`: deterministic core (no `HashMap`, no wall clocks; `#![forbid(unsafe_code)]` on `ti-kv`, `ti-sched`)
- `crates/ti-{cpu,cuda,moe,roofline}`: Cascade Lake AVX-512 kernels, `sm_75` PTX, shared 3-tier MoE policy (`ti-moe`, `#![forbid(unsafe_code)]`), hardware microbenchmarks
- `crates/ti-{qwen4,hy4,dsv41,ergo,inkling2,glm53}`: per-model engines (strictly isolated from each other)
- `crates/ti-server`: HTTP/SSE server and tokenizers (`#![forbid(unsafe_code)]`)
- `crates/ti-sim`: offline Real-Room deterministic simulation tests, bounded model checking (`bmc`), pure-`f64` differential oracles, and Miri unsafe-wrapper suites (`#![forbid(unsafe_code)]`)

## Build and verify

Cargo builds, `sm_75` PTX compilation, and Nix package builds target `x86_64-linux` (`trajanus` / `tiberius`). On macOS (`air`), run `--static-only` locally and dispatch Linux verification via `just remote-*`.

```bash
# Static checks and parallel Python/shell self-tests (safe on macOS air; no cargo)
./scripts/verify.sh --static-only

# 1-command remote cloud-agent dispatch from macOS air to x86_64-linux builder (trajanus)
just remote-fast
just remote-full

# Direct on x86_64-linux (enter dev shell with CUDA + zstd)
nix develop
./scripts/verify.sh --fast-release           # incremental fast-release + DST + VBMI/PTX/SMEM audit
./scripts/verify.sh --full --seeds 128       # ThinLTO release + TI_SIM_STRESS=1 DST + full audit
./scripts/verify.sh --miri                   # standalone Miri UB check (bmc + miri_unsafe)
nix build .#tiberius-infer                   # x86_64-linux package build
```

See `just --list` for shorthand targets (`frontier-inbox`, `frontier-curve`, `ptx-audit`, `remote-*`, `jj-land*`). Hardware rooflines, oracle tolerances, and benchmark history live in [GOAL.md](GOAL.md), [FRONTIER.md](FRONTIER.md), and [AGENTS.md](AGENTS.md).

## License

GNU Affero General Public License v3.0 or later ([LICENSE](LICENSE)).
