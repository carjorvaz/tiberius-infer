{
  description = "tiberius-infer: zero-dependency Rust + sm_75 CUDA + AVX-512 inference engine";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-26.11";
  };

  outputs =
    { self, nixpkgs }:
    let
      lib = nixpkgs.lib;

      allowedUnfree = [
        "cccl"
        "cuda_cccl"
        "cuda_crt"
        "cuda_cudart"
        "cuda_nvcc"
        "cuda_nvrtc"
        "cuda_nvtx"
        "cuda_sanitizer_api"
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
            "ti-muse-parity"
            "ti-nemochonk-parity"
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
              (c.cccl or c.cuda_cccl)
              c.libcublas
              (lib.getDev c.libcublas)
              (lib.getOutput "include" c.libcublas)
              (lib.getLib c.libcublas)
            ]
            ++ lib.optional (
              c ? cuda_crt && lib.meta.availableOn pkgs.stdenv.hostPlatform c.cuda_crt
            ) c.cuda_crt;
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
            seen_bases=":"
            for cu in "''${cu_files[@]}"; do
              base="$(basename "$cu" .cu)"
              ptx="ptx_out/$base.ptx"
              case "$seen_bases" in
                *":$base:"*)
                  echo "ERROR: duplicate CUDA kernel basename: $cu -> $ptx" >&2
                  exit 1
                  ;;
              esac
              seen_bases="''${seen_bases}''${base}:"
              nvcc_flags=(-O3 -arch=sm_75 --use_fast_math -ptx)
              case "$cu" in
                crates/ti-cuda/kernels/sm75_*.cu) ;;
                *) nvcc_flags+=(-std=c++17) ;;
              esac
              "${cudaHome}/bin/nvcc" "''${nvcc_flags[@]}" "$cu" -o "$ptx" &
              pids+=("$!")
            done

            cargo build --release --offline --locked --workspace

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
            export TI_SIM_STRESS=1
            export TI_SIM_SEEDS=128
            export TI_SIM_TICKS=256
            cargo test --release -p ti-sim --offline --locked

            ${pkgs.python3}/bin/python3 ${./scripts/ptx_audit.py} --audit-vbmi \
              ${lib.concatMapStringsSep " \\\n              " (bin: "target/release/${bin}") binaries}

            shopt -s nullglob
            ptx_files=(ptx_out/*.ptx)
            shopt -u nullglob
            if [ "''${#ptx_files[@]}" -eq 0 ]; then
              echo "ERROR: no compiled PTX files found in ptx_out/" >&2
              exit 1
            fi
            for ptx_out in "''${ptx_files[@]}"; do
              test -s "$ptx_out"
            done
            ${pkgs.python3}/bin/python3 ${./scripts/ptx_audit.py} --audit-ptx "''${ptx_files[@]}"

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
                --prefix PATH : "${
                  lib.makeBinPath [
                    pkgs.zstd
                    pkgs.libndctl
                  ]
                }" \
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
            description = "Zero-dependency Rust + sm_75 PTX + AVX-512 inference engine (ti-hy4, ti-dsv41, ti-qwen4, ti-ergo, ti-inkling2, ti-glm53, ti-muse, ti-nemochonk, ti-moe)";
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
            flake.nix \
            justfile \
            scripts/verify.sh \
            scripts/ptx_audit.py \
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

          ${pkgs.python3}/bin/python3 scripts/ptx_audit.py --self-test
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
                difftastic
                git
                jujutsu
                just
                nixfmt
                python3
                ruff
                shellcheck
              ]
              ++ lib.optionals (system == "x86_64-linux") [
                pkgs.cargo
                pkgs.ipmitool
                pkgs.libndctl
                pkgs.rustc
                pkgs.zstd
                pkgs.cudaPackages.cuda_nvcc
                pkgs.cudaPackages.cuda_cudart
                pkgs.cudaPackages.cuda_sanitizer_api
                pkgs.cudaPackages.libcublas
              ]
              ++ lib.optional (
                system == "x86_64-linux"
                && pkgs.cudaPackages ? cuda_crt
                && lib.meta.availableOn pkgs.stdenv.hostPlatform pkgs.cudaPackages.cuda_crt
              ) pkgs.cudaPackages.cuda_crt;

            shellHook = ''
              ${lib.optionalString (system == "x86_64-linux") ''
                export LD_LIBRARY_PATH="${
                  lib.makeLibraryPath [
                    pkgs.zstd
                    pkgs.cudaPackages.cuda_cudart
                    pkgs.cudaPackages.libcublas
                  ]
                }:/run/opengl-driver/lib:''${LD_LIBRARY_PATH:-}"
                echo "tiberius-infer shell (x86_64-linux): run 'just --list', './scripts/verify.sh --fast-release', or './scripts/verify.sh --full --seeds 128'"
              ''}
              ${lib.optionalString (system == "aarch64-darwin") ''
                echo "tiberius-infer shell (macOS air — eval/static only; never run cargo locally): run './scripts/verify.sh --static-only' or 'just remote-full' (trajanus)"
              ''}
            '';
          };
        }
      );
    };
}
