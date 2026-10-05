#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
spike_dir="$(cd "${script_dir}/.." && pwd)"
results_root="${spike_dir}/results"
run_dir="${1:-}"

if [[ -z "${run_dir}" ]]; then
  run_dir="$(find "${results_root}" -maxdepth 1 -type d -name 'run_*' | sort | tail -n 1)"
fi
if [[ -z "${run_dir}" || ! -d "${run_dir}" ]]; then
  echo "usage: $0 [path-to-run-directory]" >&2
  exit 2
fi

run_name="$(basename "${run_dir}")"
archive="${results_root}/${run_name}.tar.gz"
package_tmp="$(mktemp -d)"
trap 'rm -rf "${package_tmp}"' EXIT

mkdir -p "${package_tmp}/${run_name}"
cp -R "${run_dir}/." "${package_tmp}/${run_name}/"
cp \
  "${spike_dir}/API_AUDIT.md" \
  "${spike_dir}/NATIVE_HANDLE_MATRIX.md" \
  "${spike_dir}/PLANNER_HOOK_AUDIT.md" \
  "${spike_dir}/SUBSTRATE_SPIKE_REPORT.md" \
  "${package_tmp}/"

tar -C "${package_tmp}" -czf "${archive}" .
echo "Created ${archive}"
