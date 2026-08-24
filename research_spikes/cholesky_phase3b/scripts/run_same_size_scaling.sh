#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 OUTPUT_DIR" >&2
  exit 2
fi

output_dir=$1
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
phase3b_dir=$(cd -- "${script_dir}/.." && pwd)
plans_dir="${phase3b_dir}/same_size/plans"
binary="${phase3b_dir}/build-minerva/planned_cholesky"
library_path="${CONDA_PREFIX:-/data/users/chjing/miniforge3/envs/cuda-env}/lib:/lib/x86_64-linux-gnu"
workload_regex=${SAME_SIZE_WORKLOAD_REGEX:-.*}
plan_regex=${SAME_SIZE_PLAN_REGEX:-.*}
measurement_repetitions=${SAME_SIZE_REPETITIONS:-5}

workloads=(
  fine_16x16_tile2048:16:2048
  coarse_8x8_tile4096:8:4096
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
  local plan=$4
  local mode=$5
  local result_dir="${output_dir}/${workload}/${plan}/${mode}"
  if [[ -f ${result_dir}/summary.txt ]] && grep -q '^status=PASS$' "${result_dir}/summary.txt"; then
    echo "SKIP_COMPLETE ${workload}/${plan}/${mode}"
    return
  fi

  local temporary_dir
  temporary_dir=$(sudo -n mktemp -d "/tmp/phase3b_same_size_${plan}_${mode}.XXXXXX")
  local extra_arguments=()
  local warmup=1
  local repetitions=${measurement_repetitions}
  if [[ ${mode} == verification ]]; then
    extra_arguments+=(--verify)
    warmup=0
    repetitions=1
  else
    extra_arguments+=(--energy-batch-repetitions 1)
  fi
  mkdir -p "${result_dir}"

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
      --skip-graph-dot \
      --warmup "${warmup}" \
      --repetitions "${repetitions}" \
      "${extra_arguments[@]}" >"${result_dir}/stdout.log" 2>"${result_dir}/stderr.log"
  local status=$?
  set -e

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
  IFS=: read -r workload ntiles tile_size <<<"${workload_spec}"
  if [[ ! ${workload} =~ ${workload_regex} ]]; then
    continue
  fi
  mapfile -t plans < <(
    tail -n +2 "${plans_dir}/candidate_summary.csv" \
      | awk -F, -v workload="${workload}" '$1 == workload {print $6}'
  )
  for plan in "${plans[@]}"; do
    if [[ ! ${plan} =~ ${plan_regex} ]]; then
      continue
    fi
    run_one "${workload}" "${ntiles}" "${tile_size}" "${plan}" verification
    run_one "${workload}" "${ntiles}" "${tile_size}" "${plan}" measurement
  done
done

reset_clocks
trap - EXIT INT TERM
echo PASS >"${output_dir}/status.txt"
