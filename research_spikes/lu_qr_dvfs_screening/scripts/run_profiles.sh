#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "usage: $0 screen|full OUTPUT_DIR [TILE_SIZE]" >&2
  exit 2
fi

mode=$1
output_dir=$2
tile_size=${3:-2048}
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
study_dir=$(cd -- "${script_dir}/.." && pwd)
profiler="${study_dir}/build-minerva/lu_qr_task_profiler"
library_path="${CONDA_PREFIX:-/data/users/chjing/miniforge3/envs/cuda-env}/lib:/lib/x86_64-linux-gnu"
tasks=(LU_GETRF LU_TRSM LU_GEMM QR_GEQRF QR_ORMQR)
frequencies=(210 465 720 975 1230 1500 1755 2010 2265 2520)
IFS=, read -r -a physical_gpus <<<"${SCREEN_PHYSICAL_GPUS:-0,1,2,3}"
if [[ ${#physical_gpus[@]} -eq 0 ]]; then
  echo "SCREEN_PHYSICAL_GPUS must contain at least one device" >&2
  exit 2
fi

mkdir -p "${output_dir}/workers"
temporary_dir=$(sudo -n mktemp -d /tmp/lu_qr_dvfs_profiles.XXXXXX)
sudo -n chown "$(id -u):$(id -g)" "${temporary_dir}"

reset_clocks() {
  for physical_gpu in "${physical_gpus[@]}"; do
    sudo -n nvidia-smi -i "${physical_gpu}" -rgc >/dev/null 2>&1 || true
  done
}
cleanup() {
  reset_clocks
  sudo -n chmod -R a+rX "${temporary_dir}" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

run_profile() {
  local physical_gpu=$1
  local task=$2
  local frequency=$3
  local samples=$4
  local batches=$5
  local target_ms=$6
  local suffix=$7
  sudo -n env \
    CUDA_VISIBLE_DEVICES="${physical_gpu}" \
    LD_LIBRARY_PATH="${library_path}" \
    "${profiler}" \
      --task "${task}" \
      --device 0 \
      --tile-size "${tile_size}" \
      --frequency-mhz "${frequency}" \
      --warmup 5 \
      --latency-samples "${samples}" \
      --energy-batches "${batches}" \
      --target-batch-ms "${target_ms}" \
      --output "${temporary_dir}/${suffix}.csv" \
      >"${temporary_dir}/${suffix}.stdout.log" \
      2>"${temporary_dir}/${suffix}.stderr.log"
}

if [[ ${mode} == screen ]]; then
  for task_index in "${!tasks[@]}"; do
    physical_gpu=${physical_gpus[$((task_index % ${#physical_gpus[@]}))]}
    run_profile \
      "${physical_gpu}" "${tasks[task_index]}" 2520 9 3 250 \
      "screen_${tasks[task_index]}_tile${tile_size}_gpu${physical_gpu}"
  done
elif [[ ${mode} == full ]]; then
  worker() {
    local worker_index=$1
    local physical_gpu=$2
    for frequency_index in "${!frequencies[@]}"; do
      for task_index in "${!tasks[@]}"; do
        if (( (frequency_index * ${#tasks[@]} + task_index) % ${#physical_gpus[@]} != worker_index )); then
          continue
        fi
        run_profile \
          "${physical_gpu}" \
          "${tasks[task_index]}" \
          "${frequencies[frequency_index]}" \
          25 \
          5 \
          500 \
          "full_${tasks[task_index]}_f${frequencies[frequency_index]}_gpu${physical_gpu}"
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
else
  echo "mode must be screen or full" >&2
  exit 2
fi

reset_clocks
sudo -n chown -R "$(id -u):$(id -g)" "${temporary_dir}"
cp -a "${temporary_dir}/." "${output_dir}/workers/"
sudo -n rm -rf -- "${temporary_dir}"
trap - EXIT INT TERM

python3 "${script_dir}/analyze_profiles.py" \
  --input-dir "${output_dir}/workers" \
  --lu-output "${study_dir}/lu_task_frequency.csv" \
  --qr-output "${study_dir}/qr_task_frequency.csv" \
  --optima-output "${output_dir}/task_optima.csv"

echo PASS >"${output_dir}/status.txt"
