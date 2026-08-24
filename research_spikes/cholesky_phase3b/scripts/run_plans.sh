#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 OUTPUT_DIR [PLAN ...]" >&2
  exit 2
fi

output_dir=$1
shift
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
phase3b_dir=$(cd -- "${script_dir}/.." && pwd)
binary="${phase3b_dir}/build-minerva/planned_cholesky"
library_path="${CONDA_PREFIX:-/data/users/chjing/miniforge3/envs/cuda-env}/lib:/lib/x86_64-linux-gnu"
plans=("$@")
if [[ ${#plans[@]} -eq 0 ]]; then
  plans=(task_level_plan coarse_plan intermediate_plan_tile)
fi

mkdir -p "${output_dir}"
reset_clocks() {
  sudo -n nvidia-smi -i 0 -rgc >/dev/null 2>&1 || true
  sudo -n nvidia-smi -i 1 -rgc >/dev/null 2>&1 || true
}
restore_ownership() {
  sudo -n chown -R "$(id -u):$(id -g)" "${output_dir}" >/dev/null 2>&1 || true
}
trap 'reset_clocks; restore_ownership' EXIT INT TERM

run_one() {
  local plan=$1
  local mode=$2
  local repetitions=$3
  local result_dir="${output_dir}/${plan}/${mode}"
  local temporary_dir
  temporary_dir=$(sudo -n mktemp -d "/tmp/phase3b_${plan}_${mode}.XXXXXX")
  local extra_arguments=()
  if [[ ${mode} == verification ]]; then
    extra_arguments+=(--verify)
  else
    extra_arguments+=(--energy-batch-repetitions 10)
  fi
  mkdir -p "${result_dir}"
  set +e
  sudo -n env \
    CUDA_VISIBLE_DEVICES=0,1 \
    LD_LIBRARY_PATH="${library_path}" \
    "${binary}" \
      --plan "${phase3b_dir}/plans/${plan}.csv" \
      --results-dir "${temporary_dir}" \
      --tile-size 1024 \
      --warmup 1 \
      --repetitions "${repetitions}" \
      "${extra_arguments[@]}" >"${result_dir}/stdout.log" 2>"${result_dir}/stderr.log"
  local status=$?
  set -e
  sudo -n chmod -R a+rX "${temporary_dir}"
  cp -a "${temporary_dir}/." "${result_dir}/"
  sudo -n rm -rf -- "${temporary_dir}"
  if [[ ${status} -eq 77 ]]; then
    echo "SKIP_DVFS: ${plan} (${mode})" >&2
    exit 77
  fi
  if [[ ${status} -ne 0 ]]; then
    echo "candidate failed: ${plan} (${mode}); see ${result_dir}/stderr.log" >&2
    exit "${status}"
  fi
}

for plan in "${plans[@]}"; do
  run_one "${plan}" verification 1
  run_one "${plan}" measurement 5
done

reset_clocks
restore_ownership
trap - EXIT INT TERM

python3 "${script_dir}/analyze_end_to_end.py" \
  --results-dir "${output_dir}" \
  --candidate-summary "${phase3b_dir}/plans/candidate_summary.csv" \
  --raw-output "${output_dir}/raw_runs.csv" \
  --summary-output "${output_dir}/summary.csv"

if [[ -f "${phase3b_dir}/profiles/dvfs_transition_summary.csv" \
      && -f "${phase3b_dir}/profiles/dvfs_transition_batch_energy.csv" ]]; then
  "${phase3b_dir}/build-minerva/phase3b_plan_evaluator" \
    --profiles "${phase3b_dir}/profiles/task_frequency_summary.csv" \
    --transfers "${phase3b_dir}/profiles/transfer_summary.csv" \
    --dvfs "${phase3b_dir}/profiles/dvfs_transition_summary.csv" \
    --dvfs-batch-energy "${phase3b_dir}/profiles/dvfs_transition_batch_energy.csv" \
    --plans-dir "${phase3b_dir}/plans" \
    --output "${output_dir}/predictions.csv" \
    --timeline-output "${output_dir}/predicted_timelines.csv"
else
  echo "prediction deferred: retained DVFS timing/batch-energy tables are incomplete" >&2
fi
