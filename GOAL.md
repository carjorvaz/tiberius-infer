# GOAL.md — tiberius-infer Hardware Rooflines, Oracles & Scored Rungs

Machine-checkable performance targets, empirical hardware ceilings, model geometries, oracle tolerances, and hillclimbing rungs for `tiberius-infer`.
Every empirical constant below is live-measured (`[M]`) on `tiberius` or derived (`[D]`) directly from `[M]` + model geometry. Historical wave progression lives in [`FRONTIER.jsonl`](FRONTIER.jsonl) and [`FRONTIER.md`](FRONTIER.md).

## 1. Target Hardware Rooflines (`tiberius`, `[M]`)

### GPU — NVIDIA GeForce RTX 2080 Ti (22 GiB Mod, Turing `sm_75`)

| Parameter | Measured Value | Notes |
| --- | --- | --- |
| Architecture / SMs | TU102 (`sm_75`), 68 SMs, 5.50 MiB L2, 64 KiB/SM SMEM | Volatile `turing-unlock`, 280 W cap, stock 2100 SM / 7000 Mem MHz; `infer-tuned` NVML: `+1200 MHz` GDDR6 (`8000 MHz` P2 / `8200 MHz` P0), `+150 MHz` core V/F (`>= 15 MHz` below clean `+165 MHz`), SM boost floor `1500..2100 MHz`, PCIe ClockPM cleared |
| VRAM Capacity | `22,528 MiB` total (`22,184 MiB` / `21.66 GiB` CUDA-reported) | Hard watchdog cap: **`<= 21,504 MiB` (`21.0 GiB`)** |
| VRAM Bandwidth | **`585.75 GB/s`** stock float4 RO (`95.1%` of 616 GB/s); up to **`706.9 GB/s`** EDC-free @ `8200 MHz` P2 | Stock `543.39 GB/s` D2D, `499.98 GB/s` float4 copy; `infer-tuned` runs `8000 MHz` P2 with `>= 200 MHz` verified EDC-free headroom |
| Tensor Core (`turing-unlock`) | **`105.71 / 106.09 TFLOPS`** cuBLAS FP16->FP32 (`4096^3 / 8192^3`) | `92.21–95.19 TFLOPS` prefill, `85.3–128.6 TFLOPS` raw `m16n8k8`, `112.62/113.81` FP16->FP16, `15.33` FP32 SIMT |
| PCIe Gen3 x16 (pinned, 1 GiB) | **`12.26 GB/s`** H2D / **`13.20 GB/s`** D2H / **`22.67 GB/s`** bidir | 5-ch DDR4 <-> GPU DMA |
| `sm_75` MoE `__dp4a` INT4 (`16x[1536,1536]`) | `0.054 ms` (`373.0 GB/s`, M=1) -> `0.264 ms` (**`1,214 GB/s`** slot-amortized, M=16) | `q8_max_rel = 1.355e-5` (M=1), `4.097e-5` (M=8) |
| Forbidden PTX / SMEM Limit | Ban `m16n8k16`, `m16n8k32`, `cp.async`, `cp.async.bulk`, `.bf16`, `.tf32`, `nv_bfloat16`, `wgmma`; max CTA SMEM **`<= 17.5 KiB` (`17,920 B`)** | Enforced statically (`TS-L06`) + compiled `.ptx` static & dynamic `.extern .shared` audit via `scripts/ptx_audit.py` |

### CPU & Host Memory — Intel Xeon Gold 6246 (Cascade Lake-SP) + 5-Channel DDR4

| Parameter | Measured Value | Notes |
| --- | --- | --- |
| CPU Topology & ISA | 1S, 12C/24T, 3.30 base / 4.20 turbo GHz, 24.75 MiB L3 | Has `avx512f/dq/cd/bw/vl/avx512_vnni` (`vpdpbusd`); **ZERO `avx512vbmi`/`avx512vbmi2`**, zero VEX `avxvnni`, zero BF16 |
| Forbidden x86 Opcodes | `vpermb`, `vpermi2b`, `vpermt2b`, `vpmultishiftqb`, `vpcompressb`, `vpexpandb`, `vpcompressw`, `vpexpandw`, `vpshld`, `vpshrd` | Enforced via parallel `scripts/ptx_audit.py --audit-vbmi-workspace` (`objdump -d`) on every release binary |
| Zero-VBMI VNNI 1T (`ti-roofline --cpu`, `1536x1536`) | `Q8_1 x INT4`: **`22.43 GB/s`** (`44.9 GOPS`, 5.97x scalar); `Q8_1 x INT8`: **`26.51 GB/s`** (`26.5 GOPS`, 3.43x scalar) | 4–6 cores saturate 5-ch DDR4 |
| Host RAM | `156.86 GiB` 5-ch DDR4 (`MC0: A0,B0`, `MC1: D0,E0,F0`, 5x 32 GiB RDIMMs, THP `[madvise]`) | Hard watchdog cap: **`<= 145.0 GiB`** peak SysRAM; `infer-tuned` `CONFIG_NUMA_EMU=y` (`numa=fake=129G,32G:10,21,21,10`) isolates 4-ch Zone-A (`127.65 GiB`, Node 0) from 1-ch Zone-B (`32 GiB`, Node 1), preserving Optane SRAT PXMs 1..5 |
| DDR4 Streaming Read | **`70.70 GB/s`** (2M THP 24T) / `67.79 GB/s` (2M THP 12C) | 4K pages: `66.24` (12C) / `69.68 GB/s` (24T); 3.80x over 1-ch (`18.6 GB/s`); `_R4` + drafter THP arenas pin to Zone-A Node 0 via `MPOL_BIND` (`0.00 GiB` Zone-B spill, `Final SysRSS <= 135 GiB`) |

### Persistent Memory — Optane FSDAX (`/optane-pool`)

| Parameter | Measured Value | Notes |
| --- | --- | --- |
| Layout | `496 GiB` (`490 GiB` usable) 4-way 2 MiB `dm-stripe` (`pmem1..4`), XFS `dax=always` | Hard thermal cap: media **`< 78 C`**, `5/5 ok` (`ndctl`) |
| Sequential Read | **`17.53 GB/s`** (12C warm `MAP_SHARED`) / **`18.18 GB/s`** (24T) | vs `14.61 GB/s` `O_DIRECT` (8T) |
| Random 64B (`MAP_SHARED`) | **`427.5 ns`** (`2.34M IOPS`, 1T) / **`23.27M IOPS`** (8T) | Random 4K (8T): `16.48 GB/s` `MAP_SHARED` vs `11.05 GB/s` `O_DIRECT` (+49%) |
| Random 100B Engram (`ti-roofline --io`) | **`9.13M row/s`** (1T) / **`51.06M row/s`** (8T) | Live `ti-engram` on `Hy4-Flash-Engram-Q8.strata` (`62.94 GiB`, `16,500,161` pages, `524,288` seed rows): **`6.60 us/tok`** batched (`9.70M row/s`), **`11.40 us/tok`** `c=1` |

## 2. Hard Watchdog, Thermal & Benchmark Discipline

Every `accepted` run in `FRONTIER.jsonl` MUST satisfy:
- **Caps**: `peak_vram_mib <= 21,504`, `peak_sys_ram_gib <= 145.0`, `optane_max_media_c < 78 C` (`optane_all_ok == true`), `ddr4_dimm_max_c < 80 C`, `zone_b_spill_gib <= cap`, and mandatory Engram/PLE/N-gram enabled.
- **A/B Protocol**: Idle GPU preflight (`util < 5%`, `vram < 50 MiB`), median of `>= 6` reps, interleaved `control A -> candidate -> control B`.
- **Acceptance**: Candidate passes all functional/oracle/fidelity gates, beats **BOTH** flanking controls on target metric/score, and regresses **NO** tracked metric (`c1`, `c4`, `c8`, `prefill_4096`, `prefill_32000`) by `> 3%`.

## 3. Model Geometries, Footprints & Physical Ceilings (`[D]`)

### Track Family A — Hy4-Flash (`.strata` v1.0, `SQ-128` & `SQ-96` + `Engram-Q8`)

- **Architecture**: 220B total (`64B` Engram + `156B` backbone), `12B` active, `42` layers (`1` dense + `41` MoE x `512` experts, `top_k=16`, `hidden=3072`, `moe_inter=1536`, `20,992` experts). Hybrid attention: `12` DSA sparse (`kv_lora=512`, `qk_nope=192`, `qk_rope=64`, `heads=32`, `kpool=4`, `index_topk=2048`) + `30` SWA (`win=512`, `heads=64`). `4` Engram layers (`1,11,21,31`, 16 cols = 64 lookups/tok @ 100B/row). Tokenizer: `120,832` vocab, `119,744` merges.
- **`SQ-128`** (`113.65 GB` / `105.85 GiB`): dense trunk `7.29 GiB` (`6.88 GiB` excl. `dfly2`), expert histogram `(S4_K,S5_K)=5248`, `(S5_K,S6_K)=9184`, `(S6_K,S8_K)=6560` (mean `4.805 MiB`), `3.25 GB/tok` routed.
  - Physical ceiling (`[D]`): `c=1` **`29.0–36.3 tok/s`** (`h=0.25..0.40`), `c=16` **`36.4–45.5 agg tok/s`**, prefill **`800–1,100 tok/s`**. Ceiling score: **`42.785`**.
- **`SQ-96`** (`89.58 GB` / `83.43 GiB`): dense trunk `6.12 GiB`, expert histogram `(S3_K,S4_K)=6560`, `(S4_K,S5_K)=9184`, `(S5_K,S6_K)=5248` (mean `3.768 MiB`), `2.50 GB/tok` routed.
  - Physical ceiling (`[D]`): `c=1` **`37.7–47.1 tok/s`** (`h=0.25..0.40`; lifted further by `dfly2`), `c=16` **`47.3–59.1 agg tok/s`**, prefill **`900–1,300 tok/s`**. Ceiling score: **`54.585`**.

### Track Family B — DeepSeek-V4.1-Flash (`IQ2_XXS` GGUF v3 6-shard + `Engram-IQ4_NL`)

- **Architecture**: `763.2B` total (`196.6B` Engram + `551.9B` backbone), `40` MoE layers (`0..39`), `embd=5120`, `ctx=1M` (YaRN 16x), `hc=4` (Sinkhorn 20), `64` heads (`kv=1`, `d=512`, `q_lora=1280`, `o_lora=1024`, `rope=64`, `swa=128`), sparse indexer (`32` heads, `d=128`, `topk=512`, `cand=2048x8` from L20), `kv_source_layers=[2,8,14,20]`, `indexer.source_layers=[2,8,14,20,24,28,32,36]`. MoE: `384` experts, `top_k=6` (`240` evals/tok), `ffn=2304`, `1` shared expert, `scale=1.5`, `clamp=10.0`.
- **Engram (Mandatory)**: layers `[1, 14]` x `8` heads x `256`, **`103.00 GiB` `IQ4_NL`** resident on `/optane-pool` via `mmap`. **NEVER** run `-lm none`.
- **Tokenizer**: GPT-2 BPE `vocab=129,280`, `merges=127,741`.
- **Footprints**: Dense GPU trunk **`5.7367 GiB`**, `15,360` routed experts **`123.0029 GiB`** (mean `8.200 MiB/expert`; `IQ1_M=60`, `IQ2_XXS=42`, `IQ2_XS=18`), active routed bytes **`1,968 MiB/tok`** (`2.06 GB/tok`).
- **Physical Ceilings (`[D]`)**: `c=1` `14–20` (`h=0.40`), `18–26` (`h=0.55`), **`24–35 tok/s`** (`h=0.70`); batched `c=4..8` **`55–70 agg tok/s`**; prefill **`850–1,600 tok/s`**. Ceiling score: **`54.500`** (`33.500` single-slot `dsv41-http-hybrid`).
- **Regime B Reference M-Curve (`ti-dsv41-bench`)**: `M=1: 33.79 ms (29.59 tok/s)`, `M=2: 54.92 ms (1.63x)`, `M=3: 63.97 ms`, `M=4: 73.76 ms (54.23 agg, 2.18x)`, `M=6: 100.94 ms`, `M=8: 124.94 ms (64.03 agg, 3.70x)`.
- **Runtime Architecture Summary**: GPU `SoA16 v2` MoE kernels (`rel_l2 < 1e-5` GEMV/dequant, `< 1e-4` fused `moe6`/grouped), `250/250` zero-spill/zero-stack `sm_75` PTX (`compute-sanitizer` `racecheck` 0 hazards / `memcheck` 0 errors — `CUDA_ERROR_INVALID_PC (718)` FIXED), `CompactWithZ` (`argmax_prob` 24 B / `logits_topk64_z` 528 B) + opt-in zero-VRAM indexed shortlist LM-head (`TI_DSV41_DSPARK_PRUNE_VOCAB` / `TI_DSV41_DRAFT_SHORTLIST`), `1M`-ready `IDX_SUBCHUNK=32` (`-896 MiB`), real host-RAM `commit_prefix` (`radix_cache`), 2-hit W-TinyLFU `vcache` (`<= 20,900 MiB` with multi-slot/batch M=1..8 graphs), Zone-A `_R4` AVX-512 VNNI CPU MoE (`0.00 GiB` GGUF evicted), native `DSpark` (`Q2_K_R4`, `< 9.3 ms` draft step, `0 MiB` routed VRAM), and `--max-slots 1..=8` continuous batching.
- **Anti-Saturation 52-Task Fleet Capability Record (`DSv4.1-Flash-1214`, `GSQ-RCO-IQ2_XXS` + lossless `Q8_0` Engram)**: **NEW ALL-TIME #1 FLEET RECORD `47/52 (90.4%)`** (`T1 17/18`, `T2 15/16`, `T3 9/10`, `T4 6/8`, `0/10` refusals, `0` thinking truncations; 100% sweeps on Math `9/9`, Algo `10/10`, Tools `5/5`, Long-Context `3/3`; first model to crack `T3_SYS_SSA_REGISTER_ALLOC` and matching `Flash-422B` on `T4_SYS_SSA_DOMINANCE_PHI_OPT`; beats `NemoChonk-Nano-95B` LoRA `46/52` & Official `45/52`). Steady-state 8-thread `off` ran `3.5+ h` at `Optane 60–75°C (5/5 ok)` / `DIMM 64–73°C` / `CPU 70°C` (`20.4 tok/s`), whereas 12-thread `hybrid` hit `CPU 91°C / DIMM 77°C / nmem4 77°C` at `18 min` due to `inclusive=1` Zone-A duplication and `20 ms` worker spin — directly motivating **Wave A7** below.

## 4. Exact Oracle & Quality Gates

- **Offline Verification (`crates/ti-sim`, `#![forbid(unsafe_code)]`)**: **27 suites / 32 tests** (zero polling `thread::sleep`) — 9 Real-Room seeded DST suites (`kv_dst`, `sched_dst`, `format_dst`, `dsv41_dst`, `ergo_dst`, `glm53_dst`, `inkling2_dst`, `qwen4_dst`, `protocol_dst`), 11 bounded exhaustive state-space model-checking tests (`bmc_kv`, `bmc_sched`, `bmc_moe`, `bmc_dax_throttle`, `bmc_inkling2`, `bmc_glm53`, `bmc_server_{openai,anthropic}_sse`, `bmc_qwen4`, `bmc_dsv41`, `bmc_hy4`), 9 independent pure-`f64` differential suites (`diff_cpu`, `diff_dsv41`, `diff_engram`, `diff_ergo`, `diff_glm53`, `diff_hy4`, `diff_inkling2`, `diff_qwen4`, `diff_roofline_cuda`), and standalone Miri UB suites (`./scripts/verify.sh --miri` covering `bmc` + 3 `miri_unsafe` tests), parameterized by `TI_SIM_SEEDS` / `TI_SIM_TICKS` / `TI_SIM_SEED` / `TI_SIM_STRESS=1` with zero failures tolerated.
- **Hy4-Flash Oracle (`/optane-pool/hy4-oracle`, `ti-hy4-parity --gpu`)**:
  - `8/8` exact greedy tokens: `[120029, 3354, 298, 2643, 688, 737, 8933, 10784]`.
  - `88/88` activation hooks; `S_K` kernel `rel_l2 <= 4.1e-5` (GPU trunk `<= 1.17e-5`, mHC/MLA `<= 1.6e-7`); 42L GPU logit `cos >= 0.97` (`0.9886–0.9902` non-cuBLAS, `0.9738` cuBLAS).
  - Server gates (`bench_hy4.py`): `/v1/models` load, chat stop, reasoning separation, tools round-trip, Anthropic SSE streaming, `4K` + `32K` `3/3` needle retrieval, radix prefix cache (`warm_cached_toks > 0`), `greedy_repeat` (`exact == true`, `ratio == 1.0`).
- **DeepSeek-V4.1-Flash Oracle (`/optane-pool/dsv41-oracle/oracle.json`, `ti-dsv41-parity`)**:
  - Prompt `prompt_16` -> exact greedy tokens `[76405, 16, 1]` (`" Lisbon"`, `"."`, EOS).
  - Step-0 oracle top-5 `(id, logprob)`: `[(76405, -0.03148), (554, -5.19755), (33, -5.71763), (1613, -5.80676), (4588, -5.90122)]`.
  - Strict mode: exact top-5 IDs. `use_trunk_q8_1` mode: exact top-2 IDs, `>= 4/5` top-5 overlap, `lp0_err < 0.05`, `lp1_err < 0.25`.
  - Batched cuBLAS `M=20` vs `M=1`: `cos > 0.95` (`> 0.99` FP32); `169`-tok long-context predicts `76405`; `4K` + `32K` `3/3` needle retrieval.
- **Qwen4 / QFN Oracle (`ti-qwen4-parity`)**:
  - Offline pure-`f64` quant & synthetic GGUF differential oracle (`diff_qwen4`, `rel_l2 <= 1e-4`, exact greedy top-1) + live `ti-qwen4-parity --kernel-self-test` / `--ref-json` (exact top-10 routing and logit parity against reference).
- **NemoChonk-Nano-95B-A7B-Preview / Flash-422B Oracle (`/optane-pool/nemochonk-oracle/oracle.json`, `ti-nemochonk-parity`)**:
  - Offline independent pure-`f64` `MiniNano` + `MiniFlash` + `Q8_0_R16` + Wave A4–A6 (`Q4_K`, `CachePrior`, `ARENA_EXCL`, `layer_weights` `blk.52` pinning, deterministic `--build-shortlist`) differential oracle (`diff_nemochonk`, `rel_l2 <= 1e-4`) + `diff_lora` (NemoChonk + DSv4.1 `rel_l2 <= 1e-5`, bit-exact `scale=0.0`) + 128-seed `nemochonk_dst` & `dst_lora` + exhaustive `bmc_nemochonk`, `bmc_dax_cache_prior`, & `bmc_lora` + Miri `miri_nemochonk_mxfp4_r4_and_col_wdown`, `miri_q8_0_r16`, `miri_lora_and_radix`, & `miri_nemochonk_wave_a4` (`23/23` workspace Miri 0 UB, `77/77` `ti-sim` tests PASS, `120/120` `sm_75` PTX 0-spill / max static SMEM `16,928 B`).
  - Live `ti-nemochonk-parity --kernel-self-test` (all Wave A4–A6 suites incl. `norms_hc`, `gdp_r3`, `mqa_dsa`, `moe_soa16`, `q4k`, `shortlist`, `cache_prior`, `grouped4`, `coexec`, split `span` TC, `lora_r8`, `e2e_lora_mixed_c2`, `whole_graph_vs_eager` [bit-exact `max_diff=0.0`], `layer_major_span_vs_chunk`, bit-exact CUDA graphs vs eager), `compute-sanitizer` (`racecheck` 0 hazards / `memcheck` 0 errors), clean corpus `32K` Tekken shortlist (`/optane-pool/tekken-shortlist-32k.txt`, `99.929%` train / `99.626%` held-out coverage, 0 eval leakage), golden `llama.cpp` `oracle.json` (`5/5` `n4-v6` tokenizer exact, `17/17` layer checkpoints, `63/63` completion exact, `68/96` `reasoning_hw` non-majority tie `max_lp_diff=0.0`, `96/96` `code_rust`, `code_fib=0.2211 <= 0.25`, `blk.40` MTP-3 `exact_match_vs_base=true`, `3707` vcache experts; identical under `--layer-major-prefill`), `--check-determinism` (`max_logit_diff=0.0` at `scale=0.0`, `scale=1.0`, and `--mtp-shortlist 32768 --arena-excl`), and dense BF16 `eval_fidelity.py` (BF16 trunk: `kld_mean=0.002926`, `ppl_delta_pct=-0.531%`, `logit_cos=0.999428`, `top1_agree_pct=98.96%`; `--trunk-q8`: `kld_mean=0.004297`, `ppl_delta_pct=-0.168%`, `logit_cos=0.998926`, `top1_agree_pct=97.92%`, `eff_q=72.87`; opt-in `--trunk-q4k`: `+1,669` vcache slots, `kld_mean=0.032537`, `ppl_delta_pct=-2.60%`, `logit_cos=0.990094`, `top1_agree_pct=89.58%`).
- **Muse-Glimmer-1.5-30B + DFlash-2 Oracle (`/optane-pool/muse-oracle/oracle.json`, `ti-muse-parity`)**:
  - Offline independent pure-`f64` differential oracle (`diff_muse_suite`, `rel_l2 <= 1e-4`, exact greedy top-1, all 11 GSQ-RCO CPU quants) + 128-seed `dst_muse_suite` (incl. `#323` `<atem:parameter>` multi-turn & `ThinkGuardChannelRules` `to=self->to=user`) + exhaustive `bmc_muse_exhaustive` (incl. `MuseTokenEmbdPolicy` & `HYBRIDSPEC_CANDIDATE_DEPTHS`) + Miri `miri_muse_quants` (0 UB; `23/23` workspace Miri PASS, `77/77` `ti-sim` tests PASS, `115/115` `sm_75` PTX 0-spill / max static SMEM `14,336 B`).
  - Live `ti-muse-parity --kernel-self-test` (`7/7` suites: norms/NORM+NEOX RoPE/gate/SwiGLU, `Q4_K`/`Q4_0`/`Q8_0` + all 11 GSQ-RCO dtypes `GEMV(m=1..16)` + `*_to_f16` + `sm_75` INT8/F16 TC GEMM + fused `q4_k_swiglu_mt{4,8,16}` + BF16 host embd, GQA `Q8_0`/`F16` split-K=1/4/16 + multi-token `m<=16` verify + 1-pass prefill + 3-chunk SWA wrap + softcap + argmax, DFlash-2 conv/topk/Q4_0 selector, E2E synthetic GPU-vs-CPU + eager DFlash-2 lossless, bit-exact CUDA graphs vs eager), `compute-sanitizer` (`racecheck` 0 hazards / `memcheck` 0 errors), golden `llama.cpp` `oracle.json` (`5/5` tokenizer exact, `18/18` layer checkpoints `max_rel=0.00491`, `5/5` cases PASS, official 5L `DFlash-2` exact `11/45`), `--check-determinism` (`max_logit_diff=0.0`, `server_repeat_exact=true`, `prefix_cached=33`), `GSQ-RCO-IQ3_S` + `dflash-Q4_K` boot (`embd_gpu=false`, `VRAM=13,143 MiB`, `max_logit_diff=0.0`, DFlash-2 exact), Wave A2 `MUSE_A2_SMOKE_ALL_PASS`, dense BF16 `eval_fidelity.py` on `UD-Q4_K_XL` (`kld_mean=0.000944`, `kld_p99=0.003674`, `ppl=25.4785` vs `25.6035` [`-0.488%`], `logit_cos=0.999943`, `top1_agree_pct=98.92%`, `eff_q=67.87`), and `GSQ-RCO-IQ3_S` fidelity vs `UD-Q4_K_XL` `short.reference.bin` (`ppl_delta_pct=+0.97%`, `logit_cos=0.98995`, `top1_agree_pct=86.02%`, `kld_mean=0.081138 > 0.05` provisional cap; BF16 ref pending).

## 5. Reward Functions & Scored Rungs

Enforced by `./scripts/frontier.py check` against [`FRONTIER.jsonl`](FRONTIER.jsonl):

- **Hy4 / Pure-VRAM & Zone-A Tracks (`hy4` formula)**:
  `score = 0.45 * c1 + 0.25 * c4 + 0.15 * c8 + 0.15 * (0.5 * (p4k / 20) + 0.5 * (p32k / 20))`
- **DSV41 / 4-Slot QFN & 3-Tier Optane Tracks (`dsv41` formula)**:
  `score = 0.50 * c1 + 0.30 * c4 + 0.20 * (0.5 * (p4k / 20) + 0.5 * (p32k / 20))` (`c4 = 0` on single-slot `dsv41-http-hybrid`, ceiling `33.500`; `54.500` on `dsv41-iq2xxs`, `dsv41-http-off`, `dsv41-http-hybrid-ms4`; also used by 4-slot `qfn-q6k`, `qfn-iq4xs`, `qfn-iq3s`, `qfn-iq3s-dflash2`).

### Hy4-Flash Rungs

| Rung | Target Track(s) | Objective & Machine-Checkable Exit Criterion | Status |
| --- | --- | --- | --- |
| `H0` | `hy4-sq128-off`, `hy4-sq128-dfly2` | Clean Nix 6-gate baseline beating `strata-hy4` (`score >= 19.0`, `c1 >= 14.4`, `4K >= 515`, `32K >= 445`) | DONE (`19.149` / `18.943`) |
| `H1` | `hy4-sq96-off`, `hy4-sq96-dfly2` | Clean Nix `SQ-96` 6-gate frontier (`score >= 21.8`, `c1 >= 16.0 / 17.1`, `c8 >= 29.5`, `32K >= 455`) | DONE (`21.830` / `22.022`) |
| `H2` | `hy4-sq96-off`, `hy4-sq128-off` | Push `vcache` hit-rate & zero-copy CPU/GPU MoE overlap: `hy4-sq96-off` `score >= 25.0` (`c1 >= 18.5`, `c8 >= 35.0`) | DONE (`26.339` / `21.434`) |
| `H3` | `hy4-sq96-off`, `hy4-sq128-off` | Chunked cuBLAS + PCIe prefill pipelining: `prefill_4096 >= 750 tok/s`, `prefill_32000 >= 650 tok/s` | DONE (`842.6 / 751.1` & `803.9 / 747.3`) |
| `H4` | `hy4-sq96-dfly2`, `hy4-sq128-dfly2` | `dfly2` tree/adaptive draft verify lifting `sustained_c1 >= 19.0` (`sq96`) and `>= 16.5` (`sq128`) with zero `greedy_repeat` drift | DONE (`21.18` / `16.75`, `greedy=1.0`) |
| `H5` | All `hy4-*` | Close to `>= 65%` of physical roofline (`sq128 score >= 27.8`, `sq96 score >= 35.5`) under `<= 21.0 GiB` VRAM | DONE (mean `76.5%` ceiling: `43.224` / `41.839` / `33.120` / `31.162`; see `FRONTIER.md`) |
| `H6` | Hermes native `256K–1M` (`SQ-128 + dfly2`) | Native `>=256K..1M` context (ZERO YaRN, `>= Q8` KV floor), `3/3` deep needles, `>95%` multi-turn Hermes prefix hit (`<2s` TTFT), `<=21.0 GiB` VRAM, safe thermals | DONE (`256K` pure-VRAM + `512K`/`1M` Zone-B UVA; `3/3` needles, `>98%` Hermes cache hit, `<=21,460 MiB` VRAM; configs `configs/hermes-sq128-*.json`) |

### DeepSeek-V4.1-Flash Rungs

| Rung | Target Track | Objective & Machine-Checkable Exit Criterion | Status |
| --- | --- | --- | --- |
| `D0` | `dsv41-iq2xxs` | Stage 1 `tandem.cpp` reference (`score = 18.050`, `c1 = 18.49`, `startup = 431.8 s`) | DONE (`18.050`) |
| `D1` | `dsv41-iq2xxs` | Stage 2 native Rust `ti-dsv41` + `sm_75` + zero-VBMI AVX-512 + `ti-dsv41-parity` PASS (`startup < 5 s`, `score >= 26.0`) | DONE (`26.294`) |
| `D2` | `dsv41-iq2xxs` | Tuned Regime A + Regime B `_R4` CPU MoE + Round-2 `sm_75` + global W-TinyLFU `vcache` (`score >= 35.0`, `c1 >= 29.5`, `c4 >= 54.0`) | DONE (`35.834`) |
| `D3` | `dsv41-iq2xxs` | End-to-end `ti-server` HTTP qualification via `bench_dsv41.py` with all 6 gates + `32K 3/3` needles + `greedy_repeat == 1.0` + `score >= 36.5` | DONE (`39.133` combined; live HTTP 6-gate PASS) |
| `D4` | `dsv41-iq2xxs`, `dsv41-http-off`, `dsv41-http-hybrid`, `dsv41-http-hybrid-ms4` | Lossless Suffix / `DSpark Q2_K_R4 (<9.3 ms)` speculative decode lifting live HTTP coherent `c1 >= 34.0` (`score >= 39.0`) under sustained thermal caps (`CPU <= 82°C`, `DIMM <= 72°C`, `Optane <= 68°C`) | **ACTIVE OPEN RUNG (WAVE A7 — `ti-dsv41` Speed & Thermal Overhaul)**: `DSv4.1-Flash-1214` set #1 fleet eval `47/52 (90.4%)`! Wave A7 targets `TI_DSV41_ARENA_EXCL=1` (`100%` VRAM+Zone-A fit on `IQ2_XXS`, `-94%` Optane reads, `M=4` verify `80 -> ~61–64 ms`), hoisted `ti-moe::thermal::OptaneThermalPoller` + smooth pacing + `10`-thread `TI_CPU_SPIN_US=2000`, corpus-frequency `32K` DSpark shortlist (`>=99%` coverage), and `--layer-major-prefill` (`32K 754 -> ~1,200–1,350 tok/s`) |
| `D5` | `dsv41-iq2xxs` | Prefill pipeline optimization (`prefill_4096 >= 850 tok/s`, `prefill_32000 >= 750 tok/s`) lifting `score >= 43.0` (`>= 79%` ceiling) | DONE (`48.846` = `89.6%` ceiling; `32K=814.2 >= 750`, `4K=767.7`; Wave A7 layer-major split-join targets `32K >= 1,200 tok/s` on live HTTP) |

## 6. Multi-Model Fidelity-Gated Frontier & Intelligence x Speed Pareto

Enforced by `./scripts/frontier.py check`, `./scripts/frontier.py tracks`, `./scripts/frontier.py pareto`, `./scripts/frontier.py curve --html`, `./scripts/frontier.py inbox`, and `./scripts/eval_fidelity.py` (pure-`float64` KLD/PPL/cosine/top-1 evaluator with `--gate-track`, `--merge-ledger`, and `--export-frontier`).

### Quant-Fidelity Metrics & 2D Pareto Dominance

- **Required on new precision-stepping & multi-model tracks**: `kld_mean` (vs FP16/BF16 reference logits), `ppl_wikitext2` / `ppl_ref` / `ppl_delta_pct` (cross-checked within `0.15` pp), `logit_cos`, `top1_agree_pct`, and `quality_index` (`0..100`).
- **Intelligence x Speed**:
  ```text
  fidelity_factor = min(1.0, exp(-2.0 * kld_mean) * max(0.5, 1.0 - max(0.0, ppl_delta_pct) / 20.0))
  eff_quality     = quality_index * fidelity_factor
  iq_c1           = (eff_quality / 100.0) * c1_decode
  iq_score        = (eff_quality / 100.0) * score
  ```
  `frontier.py pareto` evaluates strict 2D Pareto dominance over `(c1_decode, eff_quality)` across models and quant tiers.

### Registered Multi-Model Tracks (Provisional Ceilings Pending Calibration)

| Track(s) | Crate | Memory Tier | Quant / Fidelity Caps (`kld_max`, `dPPL_max`, `cos_min`) | Status |
| --- | --- | --- | --- | --- |
| `dsv41-http-hybrid-ms4` | `ti-dsv41` | VRAM + Zone-A + Optane Engram (`Q8_0`) | `IQ2_XXS` (`0.12`, `6.0%`, `0.95`) | **ACTIVE WAVE A7 (`DSv4.1-Flash-1214` `#1 47/52 [90.4%]` fleet eval)** — `ARENA_EXCL=1` (`100%` VRAM+Zone-A fit), hoisted `OptaneThermalPoller` + `10`-thr thermal sustainability, `32K` corpus DSpark shortlist, `--layer-major-prefill` (`32K -> ~1,200–1,350 tok/s`) |
| `dsv41-iq3s-off`, `dsv41-iq3s-hybrid` (+ ISTA `DSv4.1-1214` `IQ2_XXS`/`IQ2_XS`/`IQ3_S` radar) | `ti-dsv41` / `ti-moe` | VRAM + Zone-A `_R4` (`ARENA_EXCL=1`) + Optane DAX | `IQ2_XS` / `IQ3_S` (`0.05`, `2.5%`, `0.97`, `0 GiB` Zone-B, `<=11.0 GB/s` Optane) | **RADAR / OPEN (Priority #1)** — ready for official ISTA `DSv4.1-1214` quants (`IQ2_XS ~169 GiB`: `ARENA_EXCL=1` lifts VRAM+Zone-A to `73.3%–76.6%` / `~88–92%` Zipf hit rate) |
| `dsv41-mxfp4-off` | `ti-dsv41` / `ti-moe` | VRAM + Zone-A `_R4` + Optane DAX | `MXFP4` (`0.03`, `1.5%`, `0.98`, `0 GiB` Zone-B, `<=11.0 GB/s` Optane) | **OPEN (Priority #1)** |
| `qwen4-35b-iq3xxs`, `qwen4-35b-iq3s`, `qwen4-35b-iq3s-mtp` | `ti-qwen4` | Pure VRAM + Optane `ngram-BF16` | `IQ3_XXS` / `IQ3_S` (`0.05`, `2.5%`, `0.97`) | LIVE-QUALIFIED (`qwen4-35b-iq3s` + DFlash2 `k=7`, `<=20 GiB` VRAM; `configs/qwen4-35b-iq3s.json` via `bench_qwen4.py`; `FRONTIER.jsonl` fidelity baseline pending) |
| `qfn-q6k`, `qfn-iq4xs`, `qfn-iq3s`, `qfn-iq3s-dflash2` | `ti-qwen4` | VRAM + Zone-A `_R4` + Optane `PLE-Q8_0` | `Q6_K` (`0.02`, `1.0%`, `0.99`) / `IQ4_XS` (`0.04`, `2.0%`, `0.98`) / `IQ3_S` (`0.11`, `5.0%`, `0.97`, calibrated to 3.45 bpw ISTA `GSQ-RCO-IQ3_S`) | **DEPLOYED PROD (`qfn-iq3s-dflash2`)** — 4-slot (`dsv41` formula) `512K` elastic `int8` KV + `--hc-q8` + DFlash2 `k=7`, `<=21.0 GiB` VRAM, exact top-10 routing (`wavef-qfn-iq3s-dflash2-baseline` accepted: `score=56.172`, `c1=45.17`, `sustained=49.85`, `c4=51.09`, `4K=1572.7`, `32K=2079.3`, `kld=0.0974`, `dPPL=+3.99%`, `cos=0.9840`, `top1=90.77%`) |
| `nemochonk-nano-mxfp4`, `nemochonk-nano-mxfp4-mtp` | `ti-nemochonk` | VRAM (`--trunk-q8` `Q8_0` trunk + `SoA16` `vcache` `+1,182` slots + `TI_NEMOCHONK_MTP_VRAM_WEIGHT=1.0` + `+3 MiB` `r=3` LoRA) + Zone-A `_R4`/`Q8_0_R16` (`0%` Optane spill) | `MXFP4` (`0.03`, `1.5%`, `0.98`, `top1>=85%`, `0 GiB` Zone-B) | **LIVE-QUALIFIED WAVE A6 (#1 OVERALL ALL-TIME RECORD `64.023`)** — Clean `32K` corpus-frequency Tekken draft shortlist (`/optane-pool/tekken-shortlist-32k.txt`, `99.626%` held-out cov, `d_ms 5.2 -> 2.1 ms/round` `2.48x` faster) + `TI_NEMOCHONK_MTP_VRAM_WEIGHT=1.0` on top of Wave A4 pinned split-join span prefill + `grouped4` + Wave A1–A2 `Q8_0_R16` / LoRA / CUDA Graphs (`8/8` gates + `4K/32K 3/3` needles + `greedy_repeat=1.0`, `<=21.11 GiB` VRAM; `cand-wA6-nemochonk-nano-mxfp4-mtp`: **`score=64.023`** [`+6.08% c1` interleaved A/B, `ctl_drift=0.09%`, `+1.95%` vs A4 `62.800`], `c1=59.20`, `sustained=56.63`, `c4=91.40`, `4K=687.8`, `32K=712.7`, `d_ms=2.1`, `v_ms=34.1`, `mtp_acc=45.59%`, `kld=0.004297`, `dPPL=-0.168%`, `cos=0.998926`, `top1=97.92%`, `eff_q=72.87`; `cand-wA4-nemochonk-nano-mxfp4`: **`score=59.998`**, `c1=49.88`, `c4=93.07`, `4K=704.0`, `32K=723.3`) |
| `nemochonk-flash-mxfp4`, `nemochonk-flash-mxfp4-mtp` | `ti-nemochonk` | VRAM (`--trunk-q4k`, `SoA16` `vcache` + `blk.52` `3.0x` priority pinning: `vram=122 zone_a=390 optane=0`) + Zone-A `_R4` (`--arena-excl`, `109.54 GiB` / `10,054` slots via `CAP=121856, RESERVE=8192`) + Optane DAX (`<=11.0 GB/s`, live `OptaneThermalPoller`, `CachePrior 2/2`, smooth proportional pacing `0/15/35/75/150/250ms`) | `MXFP4` (`0.03`, `1.5%`, `0.98`, `top1>=85%`, `0 GiB` Zone-B) | **LIVE-QUALIFIED WAVE A6 (#1 FLASH OVERALL RECORD `10.873` — MTP-3 BEATS MTP-OFF!)** — Wave A6 `blk.52` `3.0x` priority VRAM/Zone-A pinning (`optane=0`!) + `32K` corpus shortlist (`d_ms=14.6 ms`, `acc=53.63%`) on top of Wave A5 L1D-tiled `16x32` Cold-DAX `W_down` + 12-core Optane-first row-tiled MoE + live `OptaneThermalPoller` + smooth thermal pacing, `--trunk-q4k` fidelity PASS (`kld=0.021258`, `dPPL=+0.951%`, `cos=0.996377`, `top1=93.75%`, `eff_q=71.2`), `8/8` HTTP gates + `4K/32K 3/3` needles + `flags=[]` (`configs/nemochonk-flash-422b-mxfp4*.json`; `cand-wA6-nemochonk-flash-mxfp4-mtp`: **`score=10.873`** [`+9.80%` vs A5 `9.903`, `+6.50%` vs MTP-off `10.209`, `+49.1%` vs A4 `7.292`], `c1=11.75` [`+20.6%`], `sustained=11.60`, `c4=12.62`, `4K=118.6`, `32K=123.9`, `VRAM=21,090 MiB`, `RAM=122.04 GiB`, `Optane=75°C 5/5 ok` `1.983 GB/s`, `0` `ThermalHalt`, `zb=0.0`; `cand-wA5-nemochonk-flash-mxfp4`: **`score=10.209`**, `c1=10.82`, `sustained=11.79`, `c4=11.84`, `4K=123.2`, `32K=126.1`) |
| `muse-glimmer-30b-q4k`, `muse-glimmer-30b-q4k-dflash2` | `ti-muse` | Pure VRAM (`UD-Q4_K_XL` `17.04 GiB` draft=off / `19.11 GiB` + 5L `DFlash-2` `Q4_0_SOA`, `0 GiB` Zone-B, `0 GB/s` Optane) | `UD-Q4_K_XL` (`0.03`, `1.5%`, `0.98`, `top1>=85%`, `0 GiB` Zone-B) | **LIVE-QUALIFIED WAVE A6 (`8/8` GATES ON BOTH; `GATE_REASONING_FAIL` KILLED!)** — 52L 3:1 SWA-2048/Full-NoPE + sigmoid-gated GQA + dual-eps sandwich norms + partial-RoPE + CUDA Graphs (`base-w3-muse-glimmer-30b-q4k`: **`score=46.618`**, `c1=35.24`, `sust=34.63`, `c4=67.37`, `4K=973.8`, `32K=783.6`, `kld=0.000944`, `eff_q=67.87`; `cand-wA6-muse-glimmer-30b-q4k-dflash2`: **`score=40.396`**, first passing `8/8` gate DFlash-2 entry, exact oracle `11/45`, `c1=30.20`, `sust=33.24`, `c4=57.25`, `4K=891.0`, `32K=733.2`, `d_ms=10.7`, `v_ms=120.6`, `acc=37.38%`, `VRAM=19,588 MiB`). **ACTIVE WAVE A7 RUNG**: replace register-bound `MT<=16` `88–90`-reg GEMVs with cuBLAS FP16 TC `m=5..16` verify (`120.6 -> ~35 ms`) & restore `c4` (`59.25 -> 67.37+`) |
| `muse-glimmer-30b-gsq-iq3s`, `muse-glimmer-30b-gsq-iq3s-dflash2` | `ti-muse` | Pure VRAM (`12.51 GiB` off / `15.05 GiB` DFlash-2 `-4.64 / -4.18 GiB` VRAM via host BF16 `token_embd`, `0 GiB` Zone-B) | `GSQ-RCO-IQ3_S` (`0.05`, `2.5%`, `0.97`, `top1>=85%`, `0 GiB` Zone-B) | **STAGE 3 LIVE-VERIFIED WAVE A6 (ACTIVE WAVE A7 SPEEDUP RUNG)** — 11/11 GSQ-RCO `sm_75` kernels (`0/0` sanitizer, `max_logit_diff=0.0`, `8/8` HTTP gates PASS, `4K=945.0 / 32K=766.9`). Rejected initial Wave A6 baselines (`32.861` / `31.348`; `dPPL=+0.97%`, `cos=0.98995`, `top1=86.02%`, `kld=0.0811 > 0.05` provisional cap vs `UD-Q4_K_XL` ref, BF16 ref pending). **Wave A7 Rung**: 2-row/warp `dp4a` `_m1` kernels for `IQ3_XXS`/`Q3_K`/`Q2_K`/`IQ2_*` (`c1 21.13 -> ~45+ tok/s`) + cuBLAS FP16 TC `m=5..16` verify (`149.6 -> ~35 ms`) |
| `inkling2-mini-iq3s`, `inkling2-mini-iq3s-dspark` | `ti-inkling2` | Pure VRAM (looped MoE + `0.32B` DSpark) | `IQ3_S` (`0.05`, `2.5%`, `0.97`) | **STAGE 3 LIVE-VERIFIED** (Wave A3: `Q2_0` + all 15/15 real GSQ-RCO dtypes incl. `IQ1_S`/`IQ2_{XXS,XS,S}`, AVX-512F `f64` dot, `--cpu-self-test` + `--kernel-self-test` + real 11 GiB GGUF `--smoke-tokens 8` + `ti-server` `Inkling2ModelRunner` `configs/inkling2-mini-q2.json` `INKLING2_HTTP_SMOKE_ALL_PASS`; GPU-resident speedup & `FRONTIER.jsonl` bench pending) |
| `glm53-flash-iq3s`, `glm53-flash-iq4xs` | `ti-glm53` / `ti-moe` | VRAM + Zone-A `_R4` (+ cold Optane DAX tail) | `GSQ-RCO/IQ3_S` (`0.05`, `2.5%`, `0.97`, `<=4 GB/s` Optane) / `IQ4_XS` (`0.04`, `2.0%`, `0.98`, `<=6 GB/s`) | STAGE 0–2 ONBOARDED (offline DST/diff/BMC + `sm_75` PTX; Stage 3 live pending) |
| `glm53-iq2xxs` | `ti-glm53` / `ti-moe` | VRAM (`Q4_K/Q5_K` trunk) + Zone-A `_R4` + Optane DAX | `IQ2_XXS` (`0.12`, `6.0%`, `0.95`, `<=11.5 GB/s` Optane; `IQ3_S` rejected as thermal trap) | STAGE 0–2 ONBOARDED (offline DST/diff/BMC + `sm_75` PTX; Stage 3 live pending) |
| `ergo-iq2xxs-dspark` | `ti-ergo` / `ti-moe` | VRAM (`Q4_K` + `Ergo-dspark`) + Zone-A `_R4` + Optane DAX | `IQ2_XXS` + ReLU^2 col-major `W_down` (`0.12`, `6.0%`, `0.95`, `<=12 GB/s`, 72 C throttle; `MXFP4`/`IQ2_S+` rejected) | STAGE 0–2 ONBOARDED (offline DST/diff/BMC + `sm_75` PTX; Stage 3 live pending) |
| `kimi-k3.2-flash` | radar (pending weights) | TBD on weight drop (evaluate VRAM + Zone-A `_R4` + Optane DAX footprint) | TBD (track vs `tiberius` `<=21.0 GiB` VRAM / `<=145 GiB` RAM / `<78°C` Optane) | **RADAR (awaiting weight drop)** — monitor release geometry & quant availability (distinct from rejected `kimi-k3`) |
| `kimi-k3` | rejected (hard trap) | `978 GiB > 490 GiB` `/optane-pool`; `103.5 GiB` BF16 / `29.1 GiB` Q4 dense trunk `> 21.0 GiB` VRAM; Blackwell `P48NVFP4` | Structurally infeasible on `tiberius` (`0.04–0.11 tok/s`; REAP576 `0.8–1.5 tok/s`) | REJECTED |
