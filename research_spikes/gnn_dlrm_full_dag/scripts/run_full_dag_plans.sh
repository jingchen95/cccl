#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 OUTPUT_DIR" >&2
  exit 2
fi

output_dir=$1
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
study_dir=$(cd -- "${script_dir}/.." && pwd)
repo_root=$(cd -- "${study_dir}/../.." && pwd)
binary="${study_dir}/build-minerva/planned_mixed_dags"
plans_dir="${study_dir}/plans"
library_path="${CONDA_PREFIX:-/data/users/chjing/miniforge3/envs/cuda-env}/lib:/lib/x86_64-linux-gnu"
plan_filter=${FULL_DAG_PLAN_FILTER:-}

mkdir -p "${output_dir}"

reset_clocks() {
  sudo -n nvidia-smi -i 0,1,2,3 -rgc >/dev/null 2>&1 || true
}
trap reset_clocks EXIT INT TERM

run_one() {
  local workload=$1
  local plan=$2
  local mode=$3
  local result_dir="${output_dir}/${workload}/${plan}/${mode}"
  if [[ -f ${result_dir}/summary.txt ]] && grep -q '^status=PASS$' "${result_dir}/summary.txt"; then
    echo "SKIP_COMPLETE ${workload}/${plan}/${mode}"
    return
  fi

  local temporary_dir
  temporary_dir=$(sudo -n mktemp -d "/tmp/full_dag_${workload}_${mode}.XXXXXX")
  mkdir -p "${result_dir}"
  # Keep every NVML total-energy window comfortably above its update period.
  local extra_arguments=(--energy-batch-repetitions 50)
  if [[ ${mode} == verification ]]; then
    extra_arguments=(--verify --energy-batch-repetitions 1)
  fi

  set +e
  sudo -n env \
    CUDA_VISIBLE_DEVICES=0,1,2,3 \
    LD_LIBRARY_PATH="${library_path}" \
    "${binary}" \
      --workload "${workload}" \
      --plan "${plans_dir}/${workload}/${plan}.csv" \
      --results-dir "${temporary_dir}" \
      --transport direct \
      --warmup 1 \
      --repetitions 5 \
      --skip-graph-dot \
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

tail -n +2 "${plans_dir}/plan_manifest.csv" | while IFS=, read -r workload plan structure gpu_count policy clocks regions; do
  if [[ -n ${plan_filter} ]] && [[ ! "${workload},${plan}" =~ ${plan_filter} ]]; then
    continue
  fi
  run_one "${workload}" "${plan}" verification
  run_one "${workload}" "${plan}" measurement
done

reset_clocks
trap - EXIT INT TERM
if [[ -z ${plan_filter} ]]; then
  python3 "${script_dir}/analyze_results.py" \
    --study-dir "${study_dir}" \
    --results-dir "${output_dir}"
fi
echo PASS >"${output_dir}/status.txt"
