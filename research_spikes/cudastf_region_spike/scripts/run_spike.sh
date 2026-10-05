#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
spike_dir="$(cd "${script_dir}/.." && pwd)"
cccl_dir="$(cd "${spike_dir}/../.." && pwd)"
build_dir="${BUILD_DIR:-${spike_dir}/build}"
device_a=0
device_b=1
repetitions=20

while [[ $# -gt 0 ]]; do
  case "$1" in
    --device-a)
      device_a="$2"
      shift 2
      ;;
    --device-b)
      device_b="$2"
      shift 2
      ;;
    --repetitions)
      repetitions="$2"
      shift 2
      ;;
    --build-dir)
      build_dir="$2"
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
run_dir="${spike_dir}/results/run_${timestamp}"
mkdir -p "${run_dir}/logs"

{
  echo "CCCL_COMMIT=$(git -C "${cccl_dir}" rev-parse HEAD)"
  echo "CCCL_DESCRIBE=$(git -C "${cccl_dir}" describe --tags --always --dirty 2>/dev/null || true)"
  echo "CCCL_BRANCH=$(git -C "${cccl_dir}" branch --show-current)"
  echo "CCCL_STATUS_BEGIN"
  git -C "${cccl_dir}" status --short
  echo "CCCL_STATUS_END"
  if [[ -f "${build_dir}/build_metadata.txt" ]]; then
    echo "BUILD_METADATA_BEGIN"
    sed -n '1,200p' "${build_dir}/build_metadata.txt"
    echo "BUILD_METADATA_END"
  fi
} >"${run_dir}/version_metadata.txt"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -L >"${run_dir}/logs/nvidia-smi.stdout.log" 2>"${run_dir}/logs/nvidia-smi.stderr.log" || true
else
  echo "nvidia-smi not found" >"${run_dir}/logs/nvidia-smi.stderr.log"
fi

summary_csv="${run_dir}/spike_summary.csv"
echo "test,status,exit_code" >"${summary_csv}"
overall_failure=0

run_one() {
  local name="$1"
  local result_name="$2"
  shift 2
  local executable="${build_dir}/${name}"
  local result_dir="${run_dir}/${result_name}"
  local exit_code=0
  local status="FAIL"

  mkdir -p "${result_dir}"
  if [[ ! -x "${executable}" ]]; then
    echo "missing executable: ${executable}" >"${run_dir}/logs/${name}.stderr.log"
    exit_code=127
  elif "${executable}" --results-dir "${result_dir}" "$@" \
    >"${run_dir}/logs/${name}.stdout.log" \
    2>"${run_dir}/logs/${name}.stderr.log"; then
    exit_code=0
  else
    exit_code=$?
  fi

  if [[ -f "${result_dir}/status.txt" ]]; then
    status="$(tr -d '\r\n' <"${result_dir}/status.txt")"
  fi
  echo "${name},${status},${exit_code}" >>"${summary_csv}"
  if [[ "${status}" == "FAIL" ]]; then
    overall_failure=1
  fi
}

run_one system_probe system
cp "${run_dir}/version_metadata.txt" "${run_dir}/system/version_metadata.txt"
cp "${run_dir}/logs/nvidia-smi.stdout.log" "${run_dir}/system/nvidia-smi.stdout.log" 2>/dev/null || true
cp "${run_dir}/logs/nvidia-smi.stderr.log" "${run_dir}/system/nvidia-smi.stderr.log" 2>/dev/null || true
run_one s1_graph_visibility s1
run_one s2_task_graph_mapping s2
run_one s3_region_materialization s3 --repetitions "${repetitions}"
run_one s4_placement_variants s4 \
  --device-a "${device_a}" \
  --device-b "${device_b}" \
  --repetitions "${repetitions}"

{
  echo "# CUDASTF region spike summary"
  echo
  echo "Run directory: \`${run_dir}\`"
  echo
  echo "| Test | Status | Exit code |"
  echo "|---|---:|---:|"
  tail -n +2 "${summary_csv}" | while IFS=, read -r test status exit_code; do
    echo "| ${test} | ${status} | ${exit_code} |"
  done
} >"${run_dir}/spike_summary.md"

echo "Results: ${run_dir}"
if [[ ${overall_failure} -ne 0 ]]; then
  exit 1
fi
exit 0
