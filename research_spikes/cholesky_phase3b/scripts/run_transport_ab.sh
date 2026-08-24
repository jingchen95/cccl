#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 OUTPUT_DIR" >&2
  exit 2
fi

output_dir=$1
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
phase3b_dir=$(cd -- "${script_dir}/.." && pwd)
binary="${phase3b_dir}/build-minerva/planned_cholesky"
plan="${phase3b_dir}/extended/plans/baseline_4x4_tile1024/task_level_2gpu_high.csv"
library_path="${CONDA_PREFIX:-/data/users/chjing/miniforge3/envs/cuda-env}/lib:/lib/x86_64-linux-gnu"

mkdir -p "${output_dir}"

reset_clocks() {
  sudo -n nvidia-smi -i 0,1 -rgc >/dev/null 2>&1 || true
}
trap reset_clocks EXIT INT TERM

for transport in direct staged; do
  for mode in verification measurement; do
    result_dir="${output_dir}/${transport}/${mode}"
    temporary_dir=$(sudo -n mktemp -d "/tmp/phase3b_transport_ab_${transport}_${mode}.XXXXXX")
    extra_arguments=()
    repetitions=5
    if [[ ${mode} == verification ]]; then
      extra_arguments+=(--verify)
      repetitions=1
    else
      extra_arguments+=(--energy-batch-repetitions 10)
    fi
    mkdir -p "${result_dir}"
    sudo -n env \
      CUDA_VISIBLE_DEVICES=0,1 \
      LD_LIBRARY_PATH="${library_path}" \
      "${binary}" \
        --plan "${plan}" \
        --results-dir "${temporary_dir}" \
        --tile-size 1024 \
        --ntiles 4 \
        --transport "${transport}" \
        --warmup 1 \
        --repetitions "${repetitions}" \
        "${extra_arguments[@]}" >"${result_dir}/stdout.log" 2>"${result_dir}/stderr.log"
    sudo -n chmod -R a+rX "${temporary_dir}"
    cp -a "${temporary_dir}/." "${result_dir}/"
    sudo -n rm -rf -- "${temporary_dir}"
    reset_clocks
    echo "PASS ${transport}/${mode}"
  done
done

trap - EXIT INT TERM
