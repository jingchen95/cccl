#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 OUTPUT_DIR" >&2
  exit 2
fi

output_dir=$1
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
study_dir=$(cd -- "${script_dir}/.." && pwd)
binary="${study_dir}/build-minerva/planned_mixed_dags"
plans_dir=${CROSSOVER_PLANS_DIR:-${study_dir}/plans_crossover}
library_path="${CONDA_PREFIX:-/data/users/chjing/miniforge3/envs/cuda-env}/lib:/lib/x86_64-linux-gnu"
plan_filter=${CROSSOVER_PLAN_FILTER:-}
energy_batch=${CROSSOVER_ENERGY_BATCH_REPETITIONS:-10}
repetitions=${CROSSOVER_REPETITIONS:-5}
warmup=${CROSSOVER_WARMUP:-1}

mkdir -p "${output_dir}"

reset_clocks() {
  sudo -n nvidia-smi -i 0,1,2,3 -rgc >/dev/null 2>&1 || true
}
trap reset_clocks EXIT INT TERM

run_one() {
  local plan_id=$1 plan_file=$2 mode=$3 partitions=$4 rows=$5 nnz=$6 spmm=$7 gemm=$8
  local result_dir="${output_dir}/${plan_id}/${mode}"
  if [[ -f ${result_dir}/summary.txt ]] && grep -q '^status=PASS$' "${result_dir}/summary.txt"; then
    echo "SKIP_COMPLETE ${plan_id}/${mode}"
    return
  fi
  local temporary_dir
  temporary_dir=$(sudo -n mktemp -d "/tmp/gnn_crossover_${mode}.XXXXXX")
  mkdir -p "${result_dir}"
  local extra=(--energy-batch-repetitions "${energy_batch}")
  if [[ ${mode} == verification ]]; then
    extra=(--verify --energy-batch-repetitions 1)
  fi
  set +e
  sudo -n env CUDA_VISIBLE_DEVICES=0,1,2,3 LD_LIBRARY_PATH="${library_path}" "${binary}" \
    --workload gnn --plan "${plans_dir}/${plan_file}" --results-dir "${temporary_dir}" \
    --transport direct --warmup "${warmup}" --repetitions "${repetitions}" \
    --gnn-partitions "${partitions}" --gnn-rows "${rows}" --gnn-nnz-per-row "${nnz}" \
    --gnn-spmm-features "${spmm}" --gnn-gemm-output-width "${gemm}" --skip-graph-dot \
    "${extra[@]}" >"${result_dir}/stdout.log" 2>"${result_dir}/stderr.log"
  local status=$?
  set -e
  sudo -n chmod -R a+rX "${temporary_dir}"
  cp -a "${temporary_dir}/." "${result_dir}/"
  sudo -n rm -rf -- "${temporary_dir}"
  reset_clocks
  if [[ ${status} -eq 77 ]]; then
    echo "SKIP_DVFS ${plan_id}/${mode}" >&2
    exit 77
  fi
  if [[ ${status} -ne 0 ]]; then
    echo "FAILED ${plan_id}/${mode}; see ${result_dir}/stderr.log" >&2
    exit "${status}"
  fi
  echo "PASS ${plan_id}/${mode}"
}

tail -n +2 "${plans_dir}/gnn_crossover_manifest.csv" \
  | while IFS=, read -r workload plan_id plan_file structure partitions scale rows nnz spmm gemm wave gpu_count policy region_count clocks; do
      if [[ -n ${plan_filter} ]] && [[ ! "${plan_id}" =~ ${plan_filter} ]]; then
        continue
      fi
      run_one "${plan_id}" "${plan_file}" verification "${partitions}" "${rows}" "${nnz}" "${spmm}" "${gemm}"
      run_one "${plan_id}" "${plan_file}" measurement "${partitions}" "${rows}" "${nnz}" "${spmm}" "${gemm}"
    done

reset_clocks
trap - EXIT INT TERM
echo PASS >"${output_dir}/status.txt"
