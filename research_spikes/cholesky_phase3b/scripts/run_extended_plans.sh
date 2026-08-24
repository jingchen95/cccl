#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 OUTPUT_DIR" >&2
  exit 2
fi

output_dir=$1
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
phase3b_dir=$(cd -- "${script_dir}/.." && pwd)
plans_dir="${phase3b_dir}/extended/plans"
binary="${phase3b_dir}/build-minerva/planned_cholesky"
library_path="${CONDA_PREFIX:-/data/users/chjing/miniforge3/envs/cuda-env}/lib:/lib/x86_64-linux-gnu"

workloads=(
  baseline_4x4_tile1024:4:1024:10
  longer_4x4_tile2048:4:2048:5
  larger_6x6_tile1024:6:1024:10
  larger_longer_6x6_tile2048:6:2048:5
)

mkdir -p "${output_dir}"

reset_clocks() {
  sudo -n nvidia-smi -i 0,1,2,3 -rgc >/dev/null 2>&1 || true
}
trap reset_clocks EXIT INT TERM

run_one() {
  local workload=$1
  local ntiles=$2
  local tile_size=$3
  local batch_repetitions=$4
  local plan=$5
  local mode=$6
  local repetitions=$7
  local result_dir="${output_dir}/${workload}/${plan}/${mode}"
  if [[ -f ${result_dir}/summary.txt ]] && grep -q '^status=PASS$' "${result_dir}/summary.txt"; then
    echo "SKIP_COMPLETE ${workload}/${plan}/${mode}"
    return
  fi

  local temporary_dir
  temporary_dir=$(sudo -n mktemp -d "/tmp/phase3b_extended_${plan}_${mode}.XXXXXX")
  local extra_arguments=()
  if [[ ${mode} == verification ]]; then
    extra_arguments+=(--verify)
  else
    extra_arguments+=(--energy-batch-repetitions "${batch_repetitions}")
  fi
  mkdir -p "${result_dir}"

  local monitor_pid=
  if [[ ${mode} == measurement ]]; then
    nvidia-smi dmon -i 0,1,2,3 -s puc -d 1 -c 3600 >"${result_dir}/gpu_dmon.log" 2>&1 &
    monitor_pid=$!
  fi

  set +e
  sudo -n env \
    CUDA_VISIBLE_DEVICES=0,1,2,3 \
    LD_LIBRARY_PATH="${library_path}" \
    "${binary}" \
      --plan "${plans_dir}/${workload}/${plan}.csv" \
      --results-dir "${temporary_dir}" \
      --tile-size "${tile_size}" \
      --ntiles "${ntiles}" \
      --transport direct \
      --warmup 1 \
      --repetitions "${repetitions}" \
      "${extra_arguments[@]}" >"${result_dir}/stdout.log" 2>"${result_dir}/stderr.log"
  local status=$?
  set -e

  if [[ -n ${monitor_pid} ]]; then
    kill "${monitor_pid}" >/dev/null 2>&1 || true
    wait "${monitor_pid}" >/dev/null 2>&1 || true
  fi
  sudo -n chmod -R a+rX "${temporary_dir}"
  cp -a "${temporary_dir}/." "${result_dir}/"
  sudo -n rm -rf -- "${temporary_dir}"
  reset_clocks

  if [[ ${status} -eq 77 ]]; then
    echo "SKIP_DVFS ${workload}/${plan}/${mode}" >&2
    exit 77
  fi
  if [[ ${status} -ne 0 ]]; then
    echo "FAILED ${workload}/${plan}/${mode}; see ${result_dir}/stderr.log" >&2
    exit "${status}"
  fi
  echo "PASS ${workload}/${plan}/${mode}"
}

for workload_spec in "${workloads[@]}"; do
  IFS=: read -r workload ntiles tile_size batch_repetitions <<<"${workload_spec}"
  mapfile -t plans < <(
    tail -n +2 "${plans_dir}/candidate_summary.csv" \
      | awk -F, -v workload="${workload}" '$1 == workload {print $5}'
  )
  for plan in "${plans[@]}"; do
    run_one "${workload}" "${ntiles}" "${tile_size}" "${batch_repetitions}" "${plan}" verification 1
    run_one "${workload}" "${ntiles}" "${tile_size}" "${batch_repetitions}" "${plan}" measurement 5
  done
done

reset_clocks
trap - EXIT INT TERM

python3 "${script_dir}/analyze_extended_results.py" \
  --results-dir "${output_dir}" \
  --candidate-summary "${plans_dir}/candidate_summary.csv" \
  --raw-output "${output_dir}/raw_runs.csv" \
  --summary-output "${output_dir}/plan_results.csv"

echo PASS >"${output_dir}/status.txt"
