#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

readonly script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly spike_dir="$(cd "${script_dir}/.." && pwd)"
readonly build_dir="${BUILD_DIR:-${spike_dir}/build-phase3a-host}"
readonly results_dir="${RESULTS_DIR:-${spike_dir}/results/phase3a_local}"
readonly oracle_executable="${build_dir}/phase3a_oracle_validation"
readonly adapter_executable="${build_dir}/phase3a_logical_dag_adapter_validation"

if [[ ! -x "${oracle_executable}" ]]; then
  echo "error: Phase 3A oracle executable not found: ${oracle_executable}" >&2
  exit 1
fi

mkdir -p "${results_dir}"
"${oracle_executable}" --results-dir "${results_dir}" \
  >"${results_dir}/oracle.stdout.log" \
  2>"${results_dir}/oracle.stderr.log"

if [[ -x "${adapter_executable}" ]]; then
  "${adapter_executable}" \
    >"${results_dir}/logical_dag_adapter.stdout.log" \
    2>"${results_dir}/logical_dag_adapter.stderr.log"
else
  echo "SKIP: CUDASTF adapter executable was not built by the host-only path" \
    >"${results_dir}/logical_dag_adapter.stdout.log"
fi

echo "Results: ${results_dir}"
