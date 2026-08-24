#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 RESULTS_DIR OUTPUT_TAR_GZ" >&2
  exit 2
fi

results_dir=$(cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")
archive=$(cd -- "$(dirname -- "$2")" && pwd)/$(basename -- "$2")
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
phase3b_dir=$(cd -- "${script_dir}/.." && pwd)
manifest="${results_dir}/MANIFEST.txt"
results_relative=${results_dir#"${phase3b_dir}/"}
if [[ ${results_relative} == "${results_dir}" ]]; then
  echo "RESULTS_DIR must be inside ${phase3b_dir}" >&2
  exit 2
fi

{
  echo "created_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "cccl_commit=$(git -C "${phase3b_dir}" rev-parse HEAD)"
  echo "hostname=$(hostname)"
  echo "uname=$(uname -a)"
  nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,driver_version --format=csv,noheader
  echo "files:"
  find "${results_dir}" -type f -print | sort
} >"${manifest}"

package_paths=(
  CHOLESKY_PORT_AUDIT.md
  DEFT_REUSE_MAP.md
  PHASE3B_REPORT.md
  CMakeLists.txt
  src
  test
  plans
  profiles
  scripts
)
for optional_path in PHASE3B_EXTENDED_REPORT.md URANUS_P2P_AUDIT.md; do
  if [[ -e ${phase3b_dir}/${optional_path} ]]; then
    package_paths+=("${optional_path}")
  fi
done

tar -czf "${archive}" \
  -C "${phase3b_dir}" \
  "${package_paths[@]}" \
  "${results_relative}"
sha256sum "${archive}" >"${archive}.sha256"
