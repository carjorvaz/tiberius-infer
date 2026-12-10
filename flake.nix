{
  description = "tiberius-infer: zero-dependency Rust + sm_75 CUDA + AVX-512 inference engine";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-26.05";
  };

  outputs =
    { self, nixpkgs }:
    let
      lib = nixpkgs.lib;

      allowedUnfree = [
        "cuda_cccl"
        "cuda_cudart"
        "cuda_nvcc"
        "cuda_nvrtc"
        "cuda_nvtx"
        "libcublas"
        "libcurand"
        "libnvjitlink"
        "libnvvm"
      ];

      pkgsFor =
        system:
        import nixpkgs {
          inherit system;
          config.allowUnfreePredicate = pkg: builtins.elem (lib.getName pkg) allowedUnfree;
        };

      mkTiberiusInfer =
        pkgs:
        let
          c = pkgs.cudaPackages;

          binaries = [
            "ti-server"
            "ti-hy4-parity"
            "ti-qwen4-parity"
            "ti-ergo-parity"
            "ti-inkling2-parity"
            "ti-glm53-parity"
            "ti-inspect"
            "ti-roofline"
            "ti-dsv41-bench"
            "ti-dsv41-parity"
            "ti-dsv41-cpubench"
            "ti-gguf-inspect"
            "ti-cpu-bench"
            "ti-cuda-smoke"
            "ti-cuda-trunk-bench"
            "ti-engram-bench"
            "ti-sim"
          ];

          cudaHome = pkgs.symlinkJoin {
            name = "tiberius-infer-cuda-home";
            paths = [
              c.cuda_nvcc
              (lib.getDev c.cuda_nvcc)
              (lib.getBin c.cuda_nvcc)
              c.cuda_cudart
              (lib.getDev c.cuda_cudart)
              (lib.getLib c.cuda_cudart)
              c.cuda_cccl
              c.libcublas
              (lib.getDev c.libcublas)
              (lib.getOutput "include" c.libcublas)
              (lib.getLib c.libcublas)
            ];
            postBuild = "ln -sfn lib $out/lib64";
          };
        in
        pkgs.stdenv.mkDerivation {
          pname = "tiberius-infer";
          version = "0.1.0";

          src = lib.fileset.toSource {
            root = ./.;
            fileset = lib.fileset.unions [
              ./Cargo.toml
              ./Cargo.lock
              ./configs
              ./crates
            ];
          };

          nativeBuildInputs = [
            pkgs.cargo
            pkgs.rustc
            pkgs.makeWrapper
            pkgs.python3
            cudaHome
            pkgs.zstd
          ];

          env = {
            CUDA_HOME = cudaHome;
            CUDA_PATH = cudaHome;
            CPATH = "${cudaHome}/include";
            CPLUS_INCLUDE_PATH = "${cudaHome}/include";
          };

          buildPhase = ''
            runHook preBuild

            export CARGO_HOME="$TMPDIR/cargo-home"
            export RUSTFLAGS="-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings"
            cargo build --release --offline --locked --workspace

            mkdir -p ptx_out
            cu_files=()
            while IFS= read -r cu; do
              [ -n "$cu" ] && cu_files+=("$cu")
            done < <(find crates -type f -name '*.cu' | LC_ALL=C sort)
            if [ "''${#cu_files[@]}" -eq 0 ]; then
              echo "ERROR: no CUDA kernel sources found under crates/" >&2
              exit 1
            fi
            pids=()
            for cu in "''${cu_files[@]}"; do
              base="$(basename "$cu" .cu)"
              ptx="ptx_out/$base.ptx"
              if [ -e "$ptx" ]; then
                echo "ERROR: duplicate CUDA kernel basename: $cu -> $ptx" >&2
                exit 1
              fi
              nvcc_flags=(-O3 -arch=sm_75 --use_fast_math -ptx)
              case "$cu" in
                crates/ti-cuda/kernels/sm75_*.cu) ;;
                *) nvcc_flags+=(-std=c++17) ;;
              esac
              "${cudaHome}/bin/nvcc" "''${nvcc_flags[@]}" "$cu" -o "$ptx" &
              pids+=("$!")
            done
            for pid in "''${pids[@]}"; do
              wait "$pid"
            done

            runHook postBuild
          '';

          doCheck = true;

          checkPhase = ''
            runHook preCheck

            export CARGO_HOME="$TMPDIR/cargo-home"
            export RUSTFLAGS="-C target-cpu=cascadelake -C target-feature=-avx512vbmi,-avx512vbmi2 -D warnings"
            export LD_LIBRARY_PATH="${lib.makeLibraryPath [ pkgs.zstd ]}:''${LD_LIBRARY_PATH:-}"
            export TI_SIM_SEEDS=128
            export TI_SIM_TICKS=256
            cargo test --release --workspace --offline --locked

            if objdump -d \
              ${lib.concatMapStringsSep " \\\n              " (bin: "target/release/${bin}") binaries} \
              | grep -qE '(^|[[:space:]])(vpermb|vpermi2b|vpermt2b|vpmultishiftqb|vpcompressb|vpexpandb|vpcompressw|vpexpandw|vpshld|vpshrd)([[:space:]]|$)'; then
              echo "ERROR: AVX512-VBMI opcode leaked into Cascade Lake binary" >&2
              exit 1
            fi

            test -s ptx_out/qwen4_sm75.ptx
            if grep -qE 'm16n8k16|m16n8k32|cp\.async|\.bf16|\.tf32|wgmma\.' ptx_out/*.ptx; then
              echo "ERROR: forbidden sm_80+ PTX opcode in precompiled PTX" >&2
              exit 1
            fi

            for ptx_out in ptx_out/*.ptx; do
              ${pkgs.python3}/bin/python3 - "$ptx_out" 17920 <<'PY'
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
            done

            runHook postCheck
          '';

          installPhase = ''
            runHook preInstall

            mkdir -p "$out/bin" "$out/share/tiberius-infer/ptx"
            for bin in ${lib.concatStringsSep " " binaries}; do
              install -m755 "target/release/$bin" "$out/bin/$bin"
            done
            install -m644 ptx_out/*.ptx "$out/share/tiberius-infer/ptx/"

            for bin in ${lib.concatStringsSep " " binaries}; do
              wrapProgram "$out/bin/$bin" \
                --prefix PATH : "${lib.makeBinPath [ pkgs.zstd ]}" \
                --set-default TI_PTX_DIR "$out/share/tiberius-infer/ptx" \
                --suffix LD_LIBRARY_PATH : "${
                  lib.makeLibraryPath [
                    pkgs.zstd
                    c.cuda_cudart
                    c.libcublas
                  ]
                }"
            done

            runHook postInstall
          '';

          passthru = {
            inherit binaries;
          };

          meta = {
            description = "Rust + sm_75 PTX + AVX-512 inference engine for Hy4-Flash, DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next, and Qwen4-35B-A3B";
            license = lib.licenses.agpl3Plus;
            mainProgram = "ti-server";
            platforms = [ "x86_64-linux" ];
          };
        };

      mkSwarmHarnessCheck =
        pkgs:
        pkgs.runCommand "tiberius-infer-swarm-harness" { } ''
          cd ${./.}

          missing=0
          for path in \
            AGENTS.md \
            GOAL.md \
            LOOP.md \
            FRONTIER.jsonl \
            FRONTIER.md \
            tiger.layers.yaml \
            justfile \
            scripts/verify.sh \
            scripts/tiger_check.py \
            scripts/frontier.py \
            scripts/bench_common.py \
            scripts/bench_hy4.py \
            scripts/bench_dsv41.py \
            scripts/bench_qwen4.py \
            scripts/eval_fidelity.py; do
            if [ ! -e "$path" ]; then
              echo "missing required tiberius-infer swarm operational file: $path" >&2
              missing=1
            fi
          done
          if [ "$missing" -ne 0 ]; then
            exit 1
          fi

          if [ ! -x scripts/verify.sh ]; then
            echo "scripts/verify.sh must be executable" >&2
            exit 1
          fi

          ${pkgs.python3}/bin/python3 scripts/tiger_check.py --self-test
          ${pkgs.python3}/bin/python3 scripts/tiger_check.py
          ${pkgs.python3}/bin/python3 scripts/frontier.py --self-test
          ${pkgs.python3}/bin/python3 scripts/frontier.py check
          ${pkgs.python3}/bin/python3 scripts/frontier.py render --check
          ${pkgs.python3}/bin/python3 scripts/bench_common.py --self-test
          ${pkgs.python3}/bin/python3 scripts/bench_hy4.py --self-test
          ${pkgs.python3}/bin/python3 scripts/bench_dsv41.py --self-test
          ${pkgs.python3}/bin/python3 scripts/bench_qwen4.py --self-test
          ${pkgs.python3}/bin/python3 scripts/eval_fidelity.py --self-test

          touch "$out"
        '';
    in
    {
      packages.x86_64-linux =
        let
          pkg = mkTiberiusInfer (pkgsFor "x86_64-linux");
        in
        {
          default = pkg;
          tiberius-infer = pkg;
        };

      overlays.default =
        final: _prev:
        lib.optionalAttrs (final.stdenv.hostPlatform.system == "x86_64-linux") {
          tiberius-infer = self.packages.x86_64-linux.tiberius-infer;
        };

      checks = lib.genAttrs [ "x86_64-linux" "aarch64-darwin" ] (system: {
        swarm-harness = mkSwarmHarnessCheck (pkgsFor system);
      });

      devShells = lib.genAttrs [ "x86_64-linux" "aarch64-darwin" ] (
        system:
        let
          pkgs = pkgsFor system;
        in
        {
          default = pkgs.mkShell {
            packages =
              with pkgs;
              [
                cargo
                difftastic
                git
                jujutsu
                just
                nixfmt
                python3
                ruff
                rustc
                shellcheck
              ]
              ++ lib.optionals (system == "x86_64-linux") [
                pkgs.zstd
                pkgs.cudaPackages.cuda_nvcc
                pkgs.cudaPackages.cuda_cudart
                pkgs.cudaPackages.libcublas
              ];

            shellHook = ''
              ${lib.optionalString (system == "x86_64-linux") ''export LD_LIBRARY_PATH="${lib.makeLibraryPath [ pkgs.zstd ]}:''${LD_LIBRARY_PATH:-}"''}
              echo "tiberius-infer shell: run 'just --list' or './scripts/verify.sh --fast'"
            '';
          };
        }
      );
    };
}
