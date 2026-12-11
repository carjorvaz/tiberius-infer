# LOOP.md — Monotonic Hillclimbing Protocol

Closed-loop optimization contract for `tiberius-infer`. Hardware ceilings, oracle tolerances, and open rungs live in [`GOAL.md`](GOAL.md); repo invariants and commands live in [`AGENTS.md`](AGENTS.md).

## 1. The Hillclimbing Cycle

1. **Inspect Frontier & Pick One Rung**
   - Run `./scripts/frontier.py check`, `./scripts/frontier.py inbox` (or `--html /tmp/inbox.html`), `./scripts/frontier.py pareto`, and `./scripts/frontier.py curve --html /tmp/frontier.html`.
   - Select one open rung or prioritized decision from [`GOAL.md`](GOAL.md) / Decision Inbox (e.g. `D4`, Optane-DAX `IQ3_S`/`MXFP4`, or a multi-model track).
2. **State a Falsifiable Roofline Hypothesis**
   - Anchor to measured ceilings in `GOAL.md §1` and historical telemetry in `FRONTIER.jsonl`; predict the bottleneck shift, memory-tier budget, and expected speed/fidelity delta before editing code.
3. **Implement (Minimal Attribution OR Clean-Slate Redesign)**
   - Enforce [`AGENTS.md`](AGENTS.md) (`TS-L01..TS-L08`) and add/extend Real-Room seeded DST, bounded exhaustive `bmc`, independent pure-`f64` differential oracles, or Miri `miri_unsafe` coverage in `crates/ti-sim`.
   - **Clean-Slate Rewrite Escape Hatch**: Use minimal isolated diffs when attributing a single-knob A/B delta; **do NOT hesitate to perform a clean-slate architectural redesign** (kernel layout, memory-tier architecture, typestate/actor rewrite, or holistic IO/Mem/CPU overhaul) when local patches plateau below the physical roofline. Both paths clear identical offline and live A/B gates.
4. **Verify Offline (`./scripts/verify.sh` / `just remote-*`)**
   - `air` (macOS, eval-only): `./scripts/verify.sh --static-only`, then dispatch Linux verification via `just remote-fast` / `just remote-full` / `just remote-miri` (configurable `TI_BUILD_HOST`, default `trajanus`).
   - `trajanus` / `tiberius` (`x86_64-linux`): `./scripts/verify.sh --fast-release` (inner loop), `./scripts/verify.sh --full --seeds 128` (release gate; automatically sets `TI_SIM_STRESS=1`), and standalone `./scripts/verify.sh --miri` (`bmc` + `miri_unsafe`) when modifying unsafe wrappers or core state machines.
   - `tiberius` GPU parity whenever kernels, quants, attention, KV, or routing change: `just remote-gpu <model>` or `./scripts/verify.sh --gpu --model <model>` after idle GPU preflight.
5. **Measure Fidelity & Interleaved A/B (`control A -> candidate -> control B`)**
   - Confirm idle GPU (`util < 5%`, `vram < 50 MiB`) and safe thermals (`GOAL.md §2`).
   - On fidelity-gated or precision-stepping tracks, capture `kld_mean`, `ppl_wikitext2`/`ppl_ref`/`ppl_delta_pct`, `logit_cos`, `top1_agree_pct`, and `quality_index`.
   - Run interleaved `A -> Cand -> B` (`>= 6` reps for `c=1`); never compare against stale numbers from a different build or thermal state.
6. **Decide, Record & Land**
   - **Accept** only if all functional/oracle/fidelity gates + watchdog caps pass, candidate beats BOTH flanking controls on target metric/score, and NO tracked metric regresses by `> 3%`. Record via `./scripts/frontier.py record --status accepted --render`, verify `./scripts/frontier.py check`, and land via `just jj-land-full "<msg>"` (or `just jj-land "<msg>"` for static-only doc/harness changes), then push with `just jj-push`.
   - **Reject** honestly on any failure, regression, or cap breach: record `--status rejected` in `FRONTIER.jsonl` (so future swarms do not repeat dead ends), revert the code change, and return to Step 1.

## 2. Hard Prohibitions

- **Never game the verifier**: Never relax oracle tolerances, delete `ti-sim` seeds/assertions, skip mandatory Engram/PLE/N-gram tables (`-lm none`), or raise watchdog/thermal/fidelity caps.
- **Never trade silent quant fidelity for speed**: Stepping down precision or loosening KLD/PPL fidelity on an existing track is forbidden; every quant tier has its own track and caps in `frontier.py`.
- **Never average away a regression**: Reject any candidate regressing another tracked metric `> 3%` unless explicitly moved to a distinct track.
- **Never leave dead experiments in code**: Revert rejected code paths; retain only the `rejected` telemetry row in `FRONTIER.jsonl`.
- **Keep NixOS infra decoupled**: Keep `tiberius-infer` engine-only; bump the `nixos` flake input only on qualified milestones.
