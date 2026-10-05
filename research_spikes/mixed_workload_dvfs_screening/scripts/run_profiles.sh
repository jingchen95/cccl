#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 prescreen|full OUTPUT_DIR" >&2
  exit 2
fi

mode=$1
output_dir=$2
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
study_dir=$(cd -- "${script_dir}/.." && pwd)
profiler="${study_dir}/build-minerva/mixed_operator_profiler"
library_path="${CONDA_PREFIX:-/data/users/chjing/miniforge3/envs/cuda-env}/lib:/lib/x86_64-linux-gnu"
operators=(
  GNN_SPMM
  GNN_GEMM
  DLRM_EMBEDDING
  DLRM_GEMM
  TRANSFORMER_GEMM
  TRANSFORMER_SOFTMAX
  TRANSFORMER_LAYERNORM
  TRANSFORMER_QK
)
if [[ ${mode} == prescreen ]]; then
  frequencies=(210 2520)
  latency_samples=9
  energy_batches=3
  target_batch_ms=250
elif [[ ${mode} == full ]]; then
  frequencies=(210 465 720 975 1230 1500 1755 2010 2265 2520)
  latency_samples=25
  energy_batches=5
  target_batch_ms=500
else
  echo "mode must be prescreen or full" >&2
  exit 2
fi

IFS=, read -r -a physical_gpus <<<"${SCREEN_PHYSICAL_GPUS:-2,3}"
if [[ ${#physical_gpus[@]} -eq 0 ]]; then
  echo "SCREEN_PHYSICAL_GPUS must contain at least one GPU" >&2
  exit 2
fi

mkdir -p "${output_dir}/workers"
temporary_dir=$(sudo -n mktemp -d /tmp/mixed_dvfs_profiles.XXXXXX)
sudo -n chown "$(id -u):$(id -g)" "${temporary_dir}"

reset_clocks() {
  for physical_gpu in "${physical_gpus[@]}"; do
    sudo -n nvidia-smi -i "${physical_gpu}" -rgc >/dev/null 2>&1 || true
  done
}
cleanup() {
  reset_clocks
  sudo -n rm -rf -- "${temporary_dir}" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

run_profile() {
  local physical_gpu=$1
  local operation=$2
  local frequency=$3
  local suffix=$4
  sudo -n env \
    CUDA_VISIBLE_DEVICES="${physical_gpu}" \
    LD_LIBRARY_PATH="${library_path}" \
    "${profiler}" \
      --operator "${operation}" \
      --device 0 \
      --frequency-mhz "${frequency}" \
      --warmup 5 \
      --latency-samples "${latency_samples}" \
      --energy-batches "${energy_batches}" \
      --target-batch-ms "${target_batch_ms}" \
      --output "${temporary_dir}/${suffix}.csv" \
      >"${temporary_dir}/${suffix}.stdout.log" \
      2>"${temporary_dir}/${suffix}.stderr.log"
  sudo -n nvidia-smi -i "${physical_gpu}" -rgc >/dev/null
}

worker() {
  local worker_index=$1
  local physical_gpu=$2
  for frequency_index in "${!frequencies[@]}"; do
    for operator_index in "${!operators[@]}"; do
      if (( (frequency_index * ${#operators[@]} + operator_index) % ${#physical_gpus[@]} != worker_index )); then
        continue
      fi
      local suffix="${mode}_${operators[operator_index]}_f${frequencies[frequency_index]}_gpu${physical_gpu}"
      run_profile \
        "${physical_gpu}" \
        "${operators[operator_index]}" \
        "${frequencies[frequency_index]}" \
        "${suffix}"
    done
  done
}

worker_pids=()
for worker_index in "${!physical_gpus[@]}"; do
  worker "${worker_index}" "${physical_gpus[worker_index]}" &
  worker_pids+=("$!")
done
for worker_pid in "${worker_pids[@]}"; do
  wait "${worker_pid}"
done

reset_clocks
sudo -n chmod -R a+rX "${temporary_dir}"
cp -a "${temporary_dir}/." "${output_dir}/workers/"
sudo -n rm -rf -- "${temporary_dir}"
trap - EXIT INT TERM

echo PASS >"${output_dir}/status.txt"
