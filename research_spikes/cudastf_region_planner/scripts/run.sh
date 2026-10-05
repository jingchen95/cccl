#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

readonly script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly spike_dir="$(cd "${script_dir}/.." && pwd)"
readonly cccl_dir="$(cd "${spike_dir}/../.." && pwd)"
readonly build_dir="${BUILD_DIR:-${spike_dir}/build}"
readonly timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
readonly run_dir="${RESULTS_DIR:-${spike_dir}/results/run_${timestamp}}"
readonly executable="${build_dir}/region_planner_validation"
readonly device_a="${DEVICE_A:-0}"
readonly device_b="${DEVICE_B:-1}"
readonly high_clock_mhz="${HIGH_CLOCK_MHZ:-}"
readonly low_clock_mhz="${LOW_CLOCK_MHZ:-}"

if [[ ! -x "${executable}" ]]; then
  echo "error: validation executable not found: ${executable}" >&2
  exit 1
fi

mkdir -p \
  "${run_dir}/plan_a" \
  "${run_dir}/plan_b" \
  "${run_dir}/plan_p0" \
  "${run_dir}/plan_p1" \
  "${run_dir}/plan_c" \
  "${run_dir}/plan_d"
{
  echo "CCCL_COMMIT=$(git -C "${cccl_dir}" rev-parse HEAD)"
  echo "CCCL_STATUS_BEGIN"
  git -C "${cccl_dir}" status --short
  echo "CCCL_STATUS_END"
  echo "HOSTNAME=$(hostname -s)"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
  nvidia-smi -L 2>&1 || true
  if [[ -f "${build_dir}/build_metadata.txt" ]]; then
    echo "BUILD_METADATA_BEGIN"
    sed -n '1,200p' "${build_dir}/build_metadata.txt"
    echo "BUILD_METADATA_END"
  fi
} >"${run_dir}/environment.txt"

run_plan() {
  local plan="$1"
  shift
  "${executable}" --plan "${plan}" "$@" --results-dir "${run_dir}/plan_${plan}" \
    >"${run_dir}/plan_${plan}/stdout.log" 2>"${run_dir}/plan_${plan}/stderr.log" || true
}

run_plan a
run_plan b
run_plan p0 --device-a "${device_a}" --device-b "${device_b}"
run_plan p1 --device-a "${device_a}" --device-b "${device_b}"
run_plan c --device-a "${device_a}" --device-b "${device_b}"
if [[ -n "${high_clock_mhz}" && -n "${low_clock_mhz}" ]]; then
  run_plan d \
    --device-a "${device_a}" \
    --device-b "${device_b}" \
    --high-clock-mhz "${high_clock_mhz}" \
    --low-clock-mhz "${low_clock_mhz}"
else
  echo "SKIP_DVFS" >"${run_dir}/plan_d/status.txt"
  printf 'plan=d\nstatus=SKIP_DVFS\nreason=CLOCKS_NOT_SUPPLIED\n' >"${run_dir}/plan_d/summary.txt"
fi

{
  echo "plan,status"
  echo "a,$(tr -d '\r\n' <"${run_dir}/plan_a/status.txt")"
  echo "b,$(tr -d '\r\n' <"${run_dir}/plan_b/status.txt")"
  echo "p0,$(tr -d '\r\n' <"${run_dir}/plan_p0/status.txt")"
  echo "p1,$(tr -d '\r\n' <"${run_dir}/plan_p1/status.txt")"
  echo "c,$(tr -d '\r\n' <"${run_dir}/plan_c/status.txt")"
  echo "d,$(tr -d '\r\n' <"${run_dir}/plan_d/status.txt")"
} >"${run_dir}/summary.csv"

echo "Results: ${run_dir}"

if grep -q ',FAIL$' "${run_dir}/summary.csv"; then
  exit 1
fi
