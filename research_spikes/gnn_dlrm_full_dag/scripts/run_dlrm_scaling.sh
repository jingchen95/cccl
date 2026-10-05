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
plans_dir="${study_dir}/plans_scaling"
library_path="${CONDA_PREFIX:-/data/users/chjing/miniforge3/envs/cuda-env}/lib:/lib/x86_64-linux-gnu"
plan_filter=${DLRM_PLAN_FILTER:-}
mkdir -p "${output_dir}"

reset_clocks() { sudo -n nvidia-smi -i 0,1,2,3 -rgc >/dev/null 2>&1 || true; }
trap reset_clocks EXIT INT TERM

run_one() {
  local plan_id=$1 plan_file=$2 mode=$3
  local result_dir="${output_dir}/${plan_id}/${mode}"
  if [[ -f ${result_dir}/summary.txt ]] && grep -q '^status=PASS$' "${result_dir}/summary.txt"; then
    echo "SKIP_COMPLETE ${plan_id}/${mode}"; return
  fi
  local tmp
  tmp=$(sudo -n mktemp -d "/tmp/dlrm_scaling_${mode}.XXXXXX")
  mkdir -p "${result_dir}"
  local extra=(--energy-batch-repetitions 50)
  if [[ ${mode} == verification ]]; then extra=(--verify --energy-batch-repetitions 1); fi
  set +e
  sudo -n env CUDA_VISIBLE_DEVICES=0,1,2,3 LD_LIBRARY_PATH="${library_path}" \
    "${binary}" --workload dlrm --plan "${plans_dir}/${plan_file}" --results-dir "${tmp}" \
    --transport direct --warmup 1 --repetitions 5 --skip-graph-dot "${extra[@]}" \
    >"${result_dir}/stdout.log" 2>"${result_dir}/stderr.log"
  local status=$?
  set -e
  sudo -n chmod -R a+rX "${tmp}"
  cp -a "${tmp}/." "${result_dir}/"
  sudo -n rm -rf -- "${tmp}"
  reset_clocks
  if [[ ${status} -eq 77 ]]; then echo "SKIP_DVFS ${plan_id}/${mode}" >&2; exit 77; fi
  if [[ ${status} -ne 0 ]]; then echo "FAILED ${plan_id}/${mode}" >&2; exit "${status}"; fi
  echo "PASS ${plan_id}/${mode}"
}

tail -n +2 "${plans_dir}/dlrm_plan_manifest.csv" \
  | while IFS=, read -r workload plan_id plan_file structure gpu_count policy region_count batch tables table_rows embed_width bottom_width top_width; do
      if [[ -n ${plan_filter} ]] && [[ ! "${plan_id}" =~ ${plan_filter} ]]; then continue; fi
      run_one "${plan_id}" "${plan_file}" verification
      run_one "${plan_id}" "${plan_file}" measurement
    done
reset_clocks
trap - EXIT INT TERM
echo PASS >"${output_dir}/status.txt"
