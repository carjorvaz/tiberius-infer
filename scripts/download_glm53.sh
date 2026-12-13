#!/usr/bin/env bash
set -euo pipefail

SELF_PATH="${BASH_SOURCE[0]}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
PROFILE=""
POOL_DIR="/optane-pool/models/glm53"
PMEM0_DIR=""
JOBS=4
DRY_RUN=0
SKIP_SPACE_CHECK=0

KINDLING_REPO="kindlingai/glm-5.3-exlr8-k2-k3-k4"
KRISHANDO_REPO="Krishando/GLM-5.3-mixed-K-EXL3"

usage() {
  cat <<'EOF'
Usage: ./scripts/download_glm53.sh --profile <PROFILE> [OPTIONS]

Profiles:
  bit400     kindlingai/glm-5.3-exlr8-k2-k3-k4 (exlr8-manifest-bit400.json, ~357 GiB)
  qh387      kindlingai/glm-5.3-exlr8-k2-k3-k4 (exlr8-manifest-qh387.safetensors, ~391 GiB)
  qh322      kindlingai/glm-5.3-exlr8-k2-k3-k4 (exlr8-manifest-qh322.safetensors, ~577 GiB raw)
  krishando  Krishando/GLM-5.3-mixed-K-EXL3 (39 shards, ~189.4 GiB)

Options:
  --profile <name>       Target profile: bit400 | qh387 | qh322 | krishando (required)
  --pool-dir <dir>       Primary Optane DAX directory (default: /optane-pool/models/glm53)
  --pmem0-dir <dir>      Optional secondary Optane DAX directory (e.g. /optane/models/glm53)
  --jobs <N>             Parallel resumable curl downloads, 1..16 (default: 4)
  --dry-run              Print exact shard plan and space budget without downloading
  --skip-space-check     Skip preflight free-space check
  -h, --help             Show this help message

Environment:
  HF_TOKEN               Optional Hugging Face Bearer token for authenticated downloads
  HF_ENDPOINT            Override HF base URL (default: https://huggingface.co)
EOF
}

file_size_bytes() {
  local path="$1"
  if [[ ! -f "${path}" ]]; then
    printf '0\n'
    return 0
  fi
  if stat -c %s "${path}" 2>/dev/null; then
    return 0
  fi
  stat -f %z "${path}" 2>/dev/null || printf '0\n'
}

avail_gib_for_path() {
  local dir="$1"
  local probe="${dir}"
  while [[ ! -d "${probe}" && "${probe}" != "/" ]]; do
    probe="$(dirname "${probe}")"
  done
  local kb
  kb="$(df -Pk "${probe}" | awk 'NR==2 {print $4}')"
  if [[ -z "${kb}" ]]; then
    printf '0\n'
    return 0
  fi
  awk -v k="${kb}" 'BEGIN { printf "%.1f\n", k / 1048576.0 }'
}

remote_content_length() {
  local url="$1"
  local -a hdr_args=()
  if [[ -n "${HF_TOKEN:-}" ]]; then
    hdr_args=(-H "Authorization: Bearer ${HF_TOKEN}")
  fi
  local len
  len="$(
    curl -fsSLI --connect-timeout 30 --retry 3 --retry-delay 2 \
      "${hdr_args[@]}" "${url}" 2>/dev/null \
      | tr -d '\r' \
      | awk 'tolower($1) == "content-length:" { v = $2 } END { if (v ~ /^[0-9]+$/) print v; else print 0 }'
  )" || len="0"
  printf '%s\n' "${len:-0}"
}

fetch_one() {
  local repo="$1"
  local rel="$2"
  local dst="$3"
  local url="${HF_ENDPOINT%/}/${repo}/resolve/main/${rel}"
  local part="${dst}.part"
  local parent
  parent="$(dirname "${dst}")"
  mkdir -p "${parent}"

  local expected_len
  expected_len="$(remote_content_length "${url}")"

  if [[ -f "${dst}" ]]; then
    local cur_len
    cur_len="$(file_size_bytes "${dst}")"
    if [[ "${expected_len}" -gt 0 && "${cur_len}" -eq "${expected_len}" ]]; then
      printf '[skip] %s (%s B)\n' "${rel}" "${cur_len}"
      return 0
    fi
    if [[ "${expected_len}" -eq 0 && "${cur_len}" -gt 0 ]]; then
      printf '[skip] %s (%s B, HEAD len unavailable)\n' "${rel}" "${cur_len}"
      return 0
    fi
    printf '[redo] %s (local=%s B != remote=%s B)\n' "${rel}" "${cur_len}" "${expected_len}"
    rm -f "${dst}"
  fi

  local -a curl_args=(
    -fSL
    -C -
    --retry 5
    --retry-delay 2
    --connect-timeout 30
    --no-progress-meter
  )
  if [[ -n "${HF_TOKEN:-}" ]]; then
    curl_args+=(-H "Authorization: Bearer ${HF_TOKEN}")
  fi

  printf '[pull] %s -> %s\n' "${rel}" "${dst}"
  curl "${curl_args[@]}" -o "${part}" "${url}"

  local got_len
  got_len="$(file_size_bytes "${part}")"
  if [[ "${got_len}" -eq 0 ]]; then
    printf '[FAIL] %s downloaded 0 bytes\n' "${rel}" >&2
    return 1
  fi
  if [[ "${expected_len}" -gt 0 && "${got_len}" -ne "${expected_len}" ]]; then
    printf '[FAIL] %s size mismatch: got %s B != expected %s B\n' "${rel}" "${got_len}" "${expected_len}" >&2
    return 1
  fi
  mv -f "${part}" "${dst}"
  printf '[ok]   %s (%s B)\n' "${rel}" "${got_len}"
}

if [[ "${1:-}" == "--_fetch" ]]; then
  shift
  if [[ $# -ne 3 ]]; then
    printf 'internal --_fetch requires 3 args\n' >&2
    exit 2
  fi
  fetch_one "$1" "$2" "$3"
  exit 0
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="${2:-}"
      shift 2
      ;;
    --pool-dir)
      POOL_DIR="${2:-}"
      shift 2
      ;;
    --pmem0-dir)
      PMEM0_DIR="${2:-}"
      shift 2
      ;;
    --jobs)
      JOBS="${2:-}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --skip-space-check)
      SKIP_SPACE_CHECK=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${PROFILE}" in
  bit400|qh387|qh322|krishando) ;;
  *)
    printf 'error: --profile must be one of bit400 | qh387 | qh322 | krishando\n' >&2
    usage >&2
    exit 2
    ;;
esac

if [[ -z "${POOL_DIR}" ]]; then
  printf 'error: --pool-dir cannot be empty\n' >&2
  exit 2
fi

if ! [[ "${JOBS}" =~ ^[0-9]+$ ]] || [[ "${JOBS}" -lt 1 || "${JOBS}" -gt 16 ]]; then
  printf 'error: --jobs must be an integer between 1 and 16 (got %s)\n' "${JOBS}" >&2
  exit 2
fi

if ! command -v curl >/dev/null 2>&1; then
  printf 'error: curl is required in PATH\n' >&2
  exit 1
fi

extract_manifest_width_shards() {
  local manifest_path="$1"
  python3 - "${manifest_path}" <<'PY'
import json
import struct
import sys

path = sys.argv[1]
if path.endswith(".safetensors"):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    meta = hdr.get("__metadata__", {})
    mf = json.loads(meta["manifest"])
else:
    with open(path, "r", encoding="utf-8") as f:
        mf = json.load(f)

layers = mf.get("layers", {})
needed = set()
for lk, lv in layers.items():
    layer = int(lk)
    if not isinstance(lv, dict):
        continue
    for key in ("gate", "up"):
        for row in lv.get(key, []):
            for b in row:
                needed.add((layer, int(b)))
    for b in lv.get("down", []):
        if isinstance(b, list):
            for sub in b:
                needed.add((layer, int(sub)))
        else:
            needed.add((layer, int(b)))
    sh = lv.get("shared")
    if isinstance(sh, dict):
        for key in ("gate", "up"):
            for b in sh.get(key, []):
                needed.add((layer, int(b)))
        if "down" in sh:
            needed.add((layer, int(sh["down"])))

for layer, bits in sorted(needed):
    print(f"experts/exlr8-layer-{layer:03d}.k{bits}.safetensors")
PY
}

PLAN_FILE="$(mktemp)"
cleanup() {
  rm -f "${PLAN_FILE}"
}
trap cleanup EXIT

POOL_COUNT=0
PMEM0_COUNT=0
EST_POOL_GIB="0.0"
EST_PMEM0_GIB="0.0"

add_plan_item() {
  local repo="$1"
  local rel="$2"
  local base_dir="$3"
  local dst="${base_dir%/}/${rel}"
  printf '%s\0%s\0%s\0' "${repo}" "${rel}" "${dst}" >> "${PLAN_FILE}"
  if [[ -n "${PMEM0_DIR}" && "${base_dir}" == "${PMEM0_DIR}" ]]; then
    PMEM0_COUNT=$((PMEM0_COUNT + 1))
  else
    POOL_COUNT=$((POOL_COUNT + 1))
  fi
}

build_krishando_plan() {
  local meta_files=(
    "config.json"
    "tokenizer.json"
    "tokenizer_config.json"
    "generation_config.json"
    "model.safetensors.index.json"
  )
  local rel
  for rel in "${meta_files[@]}"; do
    add_plan_item "${KRISHANDO_REPO}" "${rel}" "${POOL_DIR}"
  done
  local i
  for i in $(seq 1 39); do
    rel="$(printf 'model-%05d-of-00039.safetensors' "${i}")"
    if [[ -n "${PMEM0_DIR}" && "${i}" -ge 29 ]]; then
      add_plan_item "${KRISHANDO_REPO}" "${rel}" "${PMEM0_DIR}"
    else
      add_plan_item "${KRISHANDO_REPO}" "${rel}" "${POOL_DIR}"
    fi
  done
  if [[ -n "${PMEM0_DIR}" ]]; then
    EST_POOL_GIB="136.0"
    EST_PMEM0_GIB="53.4"
  else
    EST_POOL_GIB="189.4"
    EST_PMEM0_GIB="0.0"
  fi
}

build_kindling_common() {
  local manifest_rel="$1"
  local meta_files=(
    "config.json"
    "tokenizer.json"
    "tokenizer_config.json"
    "chat_template.jinja"
    "${manifest_rel}"
    "dense/exlr8-vocab.safetensors"
  )
  local rel
  for rel in "${meta_files[@]}"; do
    add_plan_item "${KINDLING_REPO}" "${rel}" "${POOL_DIR}"
  done
  local l
  for l in $(seq 0 78); do
    rel="$(printf 'dense/exlr8-dense-%03d.safetensors' "${l}")"
    add_plan_item "${KINDLING_REPO}" "${rel}" "${POOL_DIR}"
  done
  for l in $(seq 3 78); do
    rel="$(printf 'experts/exlr8-layer-%03d.index.safetensors' "${l}")"
    add_plan_item "${KINDLING_REPO}" "${rel}" "${POOL_DIR}"
  done
}

build_bit400_plan() {
  build_kindling_common "manifests/exlr8-manifest-bit400.json"
  local l rel
  for l in $(seq 3 77); do
    rel="$(printf 'experts/exlr8-layer-%03d.k4.safetensors' "${l}")"
    if [[ -n "${PMEM0_DIR}" && "${l}" -ge 53 ]]; then
      add_plan_item "${KINDLING_REPO}" "${rel}" "${PMEM0_DIR}"
    else
      add_plan_item "${KINDLING_REPO}" "${rel}" "${POOL_DIR}"
    fi
  done
  add_plan_item "${KINDLING_REPO}" "experts/exlr8-layer-078.k3.safetensors" "${POOL_DIR}"
  if [[ -n "${PMEM0_DIR}" ]]; then
    EST_POOL_GIB="244.2"
    EST_PMEM0_GIB="113.0"
  else
    EST_POOL_GIB="357.1"
    EST_PMEM0_GIB="0.0"
  fi
}

build_qheal_plan() {
  local manifest_rel="$1"
  local est_total="$2"
  local manifest_dst="${POOL_DIR%/}/${manifest_rel}"

  if [[ "${DRY_RUN}" -eq 0 && ! -f "${manifest_dst}" ]]; then
    fetch_one "${KINDLING_REPO}" "${manifest_rel}" "${manifest_dst}"
  fi

  build_kindling_common "${manifest_rel}"

  if [[ -f "${manifest_dst}" ]] && command -v python3 >/dev/null 2>&1; then
    local -a width_shards=()
    local line
    while IFS= read -r line; do
      if [[ -n "${line}" ]]; then
        width_shards+=("${line}")
      fi
    done < <(extract_manifest_width_shards "${manifest_dst}")

    local pmem_budget_mb=114000
    local pmem_used_mb=0
    local pool_used_mb=15270
    local rel size_mb
    for rel in "${width_shards[@]}"; do
      case "${rel}" in
        *.k2.safetensors) size_mb=2304 ;;
        *.k3.safetensors) size_mb=3469 ;;
        *.k4.safetensors) size_mb=4626 ;;
        *) size_mb=3500 ;;
      esac
      if [[ -n "${PMEM0_DIR}" && $((pmem_used_mb + size_mb)) -le "${pmem_budget_mb}" ]]; then
        add_plan_item "${KINDLING_REPO}" "${rel}" "${PMEM0_DIR}"
        pmem_used_mb=$((pmem_used_mb + size_mb))
      else
        add_plan_item "${KINDLING_REPO}" "${rel}" "${POOL_DIR}"
        pool_used_mb=$((pool_used_mb + size_mb))
      fi
    done
    EST_POOL_GIB="$(awk -v m="${pool_used_mb}" 'BEGIN { printf "%.1f", m / 1024.0 }')"
    EST_PMEM0_GIB="$(awk -v m="${pmem_used_mb}" 'BEGIN { printf "%.1f", m / 1024.0 }')"
  else
    local l rel
    for l in $(seq 3 77); do
      rel="$(printf 'experts/exlr8-layer-%03d.k4.safetensors' "${l}")"
      if [[ -n "${PMEM0_DIR}" && "${l}" -ge 53 ]]; then
        add_plan_item "${KINDLING_REPO}" "${rel}" "${PMEM0_DIR}"
      else
        add_plan_item "${KINDLING_REPO}" "${rel}" "${POOL_DIR}"
      fi
    done
    add_plan_item "${KINDLING_REPO}" "experts/exlr8-layer-078.k3.safetensors" "${POOL_DIR}"
    if [[ -n "${PMEM0_DIR}" ]]; then
      EST_POOL_GIB="$(awk -v t="${est_total}" 'BEGIN { printf "%.1f", t - 113.0 }')"
      EST_PMEM0_GIB="113.0"
    else
      EST_POOL_GIB="${est_total}"
      EST_PMEM0_GIB="0.0"
    fi
    printf '[note] %s not yet fetched locally; dry-run shows dense/index/k4 baseline (actual run resolves exact minimal k2/k3/k4 set from manifest header)\n' "${manifest_rel}"
  fi
}

case "${PROFILE}" in
  krishando)
    build_krishando_plan
    ;;
  bit400)
    build_bit400_plan
    ;;
  qh387)
    build_qheal_plan "manifests/exlr8-manifest-qh387.safetensors" "391.0"
    ;;
  qh322)
    build_qheal_plan "manifests/exlr8-manifest-qh322.safetensors" "577.2"
    ;;
esac

TOTAL_COUNT=$((POOL_COUNT + PMEM0_COUNT))
AVAIL_POOL_GIB="$(avail_gib_for_path "${POOL_DIR}")"
AVAIL_PMEM0_GIB="0.0"
if [[ -n "${PMEM0_DIR}" ]]; then
  AVAIL_PMEM0_GIB="$(avail_gib_for_path "${PMEM0_DIR}")"
fi

printf '=== GLM-5.3 Download Plan ===\n'
printf 'profile:      %s\n' "${PROFILE}"
printf 'pool_dir:     %s (%d files, est %s GiB, avail %s GiB)\n' \
  "${POOL_DIR}" "${POOL_COUNT}" "${EST_POOL_GIB}" "${AVAIL_POOL_GIB}"
if [[ -n "${PMEM0_DIR}" ]]; then
  printf 'pmem0_dir:    %s (%d files, est %s GiB, avail %s GiB)\n' \
    "${PMEM0_DIR}" "${PMEM0_COUNT}" "${EST_PMEM0_GIB}" "${AVAIL_PMEM0_GIB}"
fi
printf 'total_files:  %d (jobs=%d, hf_token=%s)\n' \
  "${TOTAL_COUNT}" "${JOBS}" "$([[ -n "${HF_TOKEN:-}" ]] && printf 'set' || printf 'unset')"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf '\n[dry-run] first 12 and last 6 planned files:\n'
  python3 - "${PLAN_FILE}" <<'PY'
import sys
data = open(sys.argv[1], "rb").read().split(b"\0")
triples = [(data[i].decode(), data[i + 1].decode(), data[i + 2].decode()) for i in range(0, len(data) - 2, 3)]
head = triples[:12]
tail = triples[-6:] if len(triples) > 18 else triples[12:]
for repo, rel, dst in head:
    print(f"  {repo}/{rel} -> {dst}")
if len(triples) > 18:
    print(f"  ... ({len(triples) - 18} more files) ...")
for repo, rel, dst in tail:
    print(f"  {repo}/{rel} -> {dst}")
PY
  exit 0
fi

if [[ "${SKIP_SPACE_CHECK}" -eq 0 ]]; then
  pool_ok="$(awk -v a="${AVAIL_POOL_GIB}" -v n="${EST_POOL_GIB}" 'BEGIN { print (a + 1.0 >= n) ? 1 : 0 }')"
  if [[ "${pool_ok}" -ne 1 ]]; then
    printf 'error: insufficient space in %s (avail=%s GiB < est=%s GiB); pass --pmem0-dir or --skip-space-check\n' \
      "${POOL_DIR}" "${AVAIL_POOL_GIB}" "${EST_POOL_GIB}" >&2
    exit 1
  fi
  if [[ -n "${PMEM0_DIR}" ]]; then
    pmem_ok="$(awk -v a="${AVAIL_PMEM0_GIB}" -v n="${EST_PMEM0_GIB}" 'BEGIN { print (a + 1.0 >= n) ? 1 : 0 }')"
    if [[ "${pmem_ok}" -ne 1 ]]; then
      printf 'error: insufficient space in %s (avail=%s GiB < est=%s GiB); pass --skip-space-check to override\n' \
        "${PMEM0_DIR}" "${AVAIL_PMEM0_GIB}" "${EST_PMEM0_GIB}" >&2
      exit 1
    fi
  fi
fi

mkdir -p "${POOL_DIR}"
if [[ -n "${PMEM0_DIR}" ]]; then
  mkdir -p "${PMEM0_DIR}"
fi

xargs -0 -P "${JOBS}" -n 3 bash "${SELF_PATH}" --_fetch < "${PLAN_FILE}"
printf '[done] GLM-5.3 profile %s staged (%d files).\n' "${PROFILE}" "${TOTAL_COUNT}"
