# tiberius-infer

Zero-dependency Rust, CUDA (`sm_75` PTX), and AVX-512 inference engine written for a single home server: a modded 22 GiB RTX 2080 Ti (Turing), a Xeon Gold 6246 (Cascade Lake-SP, AVX-512 VNNI without VBMI), 156 GiB of 5-channel DDR4, and an Optane PMEM FSDAX pool.

`ti-server` exposes OpenAI (`/v1/chat/completions`, `/v1/models`) and Anthropic (`/v1/messages`) HTTP/SSE endpoints with multi-slot prefix caching, elastic int8 KV, and speculative decoding.

## Models

- `ti-qwen4`: Qwen3.8-Flash-Next (122B IQ3_S + DFlash2, current daily driver) and Qwen4-35B-A3B (IQ3_S + DFlash2/MTP)
- `ti-hy4`: Hy4-Flash 220B (`.strata` SQ-128 / SQ-96 + Optane Engram + Dragonfly2)
- `ti-dsv41`: DeepSeek-V4.1-Flash 763B (GGUF IQ2_XXS + Optane Engram + DSpark)

## Layout

- `crates/ti-{format,kv,sched,engram}`: deterministic core (no `HashMap`, no wall clocks)
- `crates/ti-{cpu,cuda,roofline}`: Cascade Lake AVX-512 kernels, `sm_75` PTX, hardware microbenchmarks
- `crates/ti-{qwen4,hy4,dsv41}`: per-model runners (isolated from each other)
- `crates/ti-server`: HTTP/SSE server and tokenizers
- `crates/ti-sim`: offline deterministic simulation tests and pure-`f64` differential oracles

## Build and verify

```bash
# Enter dev shell (x86_64-linux with CUDA)
nix develop

# Static checks and Python self-tests (safe on non-Linux hosts)
./scripts/verify.sh --static-only

# Fast inner loop (incremental fast-release + DST/diff + VBMI/PTX audit)
./scripts/verify.sh --fast-release

# Full ThinLTO release build + full audit
./scripts/verify.sh --full --seeds 128

# Nix package build
nix build .#tiberius-infer
```

See `just --list` for shorthand targets. Hardware rooflines, oracle tolerances, and benchmark history live in [GOAL.md](GOAL.md), [FRONTIER.md](FRONTIER.md), and [AGENTS.md](AGENTS.md).

## License

GNU Affero General Public License v3.0 or later ([LICENSE](LICENSE)).
