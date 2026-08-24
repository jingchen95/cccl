#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 screen|spot|full OUTPUT_DIR [TILE_SIZE]" >&2
  exit 2
fi

mode=$1
output_dir=$2
primary_tile_size=${3:-2048}
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
phase3b_dir=$(cd -- "${script_dir}/.." && pwd)
profiler="${phase3b_dir}/build-minerva/cholesky_task_profiler"
library_path="${CONDA_PREFIX:-/data/users/chjing/miniforge3/envs/cuda-env}/lib:/lib/x86_64-linux-gnu"
tasks=(POTRF TRSM SYRK GEMM)
physical_gpus=(0 1 2 3)
worker_output_dir=$(mktemp -d /tmp/phase3b_task_profiles.XXXXXX)

mkdir -p "${output_dir}/workers"

reset_clocks() {
  for physical_gpu in "${physical_gpus[@]}"; do
    sudo -n nvidia-smi -i "${physical_gpu}" -rgc >/dev/null 2>&1 || true
  done
}
trap reset_clocks EXIT INT TERM

run_profile() {
  local physical_gpu=$1
  local task=$2
  local tile_size=$3
  local frequency=$4
  local latency_samples=$5
  local energy_batches=$6
  local target_batch_ms=$7
  local suffix=$8
  local result_file="${worker_output_dir}/${suffix}.csv"
  local log_file="${worker_output_dir}/${suffix}.log"
  sudo -n env \
    CUDA_VISIBLE_DEVICES="${physical_gpu}" \
    LD_LIBRARY_PATH="${library_path}" \
    "${profiler}" \
      --task "${task}" \
      --device 0 \
      --tile-size "${tile_size}" \
      --frequency-mhz "${frequency}" \
      --warmup 5 \
      --latency-samples "${latency_samples}" \
      --energy-batches "${energy_batches}" \
      --target-batch-ms "${target_batch_ms}" \
      --output "${result_file}" >"${log_file}" 2>&1
}

if [[ ${mode} == screen ]]; then
  for tile_size in 1024 2048; do
    worker_pids=()
    for task_index in "${!tasks[@]}"; do
      run_profile \
        "${physical_gpus[task_index]}" \
        "${tasks[task_index]}" \
        "${tile_size}" \
        2520 \
        15 \
        3 \
        200 \
        "screen_tile${tile_size}_${tasks[task_index]}_gpu${physical_gpus[task_index]}" &
      worker_pids+=("$!")
    done
    for worker_pid in "${worker_pids[@]}"; do
      wait "${worker_pid}"
    done
  done
elif [[ ${mode} == spot || ${mode} == full ]]; then
  python3 "${script_dir}/select_frequencies.py" \
    --devices 0,1,2,3 \
    --count 10 \
    --output "${output_dir}/frequency_set.csv"
  mapfile -t frequencies < <(tail -n +2 "${output_dir}/frequency_set.csv" | cut -d, -f2)

  if [[ ${mode} == spot ]]; then
    selected_frequency_indices=(0 5 7 8 9)
  else
    selected_frequency_indices=("${!frequencies[@]}")
  fi

  worker() {
    local physical_gpu=$1
    for frequency_index in "${selected_frequency_indices[@]}"; do
      for task_index in "${!tasks[@]}"; do
        if (( (frequency_index + task_index) % 4 != physical_gpu )); then
          continue
        fi
        run_profile \
          "${physical_gpu}" \
          "${tasks[task_index]}" \
          "${primary_tile_size}" \
          "${frequencies[frequency_index]}" \
          "$([[ ${mode} == spot ]] && echo 15 || echo 25)" \
          "$([[ ${mode} == spot ]] && echo 3 || echo 5)" \
          "$([[ ${mode} == spot ]] && echo 300 || echo 500)" \
          "${mode}_${tasks[task_index]}_f${frequencies[frequency_index]}_gpu${physical_gpu}"
      done
    done
  }

  worker_pids=()
  for physical_gpu in "${physical_gpus[@]}"; do
    worker "${physical_gpu}" &
    worker_pids+=("$!")
  done
  for worker_pid in "${worker_pids[@]}"; do
    wait "${worker_pid}"
  done

  # Sequential same-GPU spot checks for configurations profiled on other GPUs.
  # Select points whose sharded worker ran on a nonzero physical GPU so the
  # sequential GPU0 rerun is an actual cross-device consistency check.
  if [[ ${mode} == full ]]; then
    for task_and_frequency_index in POTRF:5 GEMM:4; do
      task=${task_and_frequency_index%%:*}
      frequency_index=${task_and_frequency_index##*:}
      run_profile \
        0 \
        "${task}" \
        "${primary_tile_size}" \
        "${frequencies[frequency_index]}" \
        15 \
        3 \
        500 \
        "spotcheck_${task}_f${frequencies[frequency_index]}_gpu0"
    done
  fi
else
  echo "mode must be screen, spot, or full" >&2
  exit 2
fi

reset_clocks
trap - EXIT INT TERM
sudo -n chown -R "$(id -u):$(id -g)" "${worker_output_dir}"
cp -a "${worker_output_dir}/." "${output_dir}/workers/"

python3 "${script_dir}/analyze_profiles.py" \
  --input-dir "${output_dir}/workers" \
  --raw-output "${output_dir}/task_frequency_raw.csv" \
  --summary-output "${output_dir}/task_frequency_summary.csv"
