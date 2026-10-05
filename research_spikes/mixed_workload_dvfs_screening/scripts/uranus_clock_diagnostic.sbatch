#!/usr/bin/env bash

#SBATCH --job-name=mixed-clock-diag
#SBATCH --partition=debug
#SBATCH --nodelist=uranus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/mixed_workload_dvfs_screening/results/clock-diag-slurm-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/mixed_workload_dvfs_screening/results/clock-diag-slurm-%j.stderr.log

set -euo pipefail

repo_root=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
study_dir="${repo_root}/research_spikes/mixed_workload_dvfs_screening"
result_dir="${study_dir}/results/clock_diagnostic_${SLURM_JOB_ID}"
profiler="${study_dir}/build-minerva/mixed_operator_profiler"
library_path=/data/users/chjing/miniforge3/envs/cuda-env/lib:/lib/x86_64-linux-gnu
temporary_dir=$(sudo -n mktemp -d /tmp/mixed_clock_diagnostic.XXXXXX)
sudo -n chown "$(id -u):$(id -g)" "${temporary_dir}"

reset_clocks() {
  for physical_gpu in 0 1 2 3; do
    sudo -n nvidia-smi -i "${physical_gpu}" -rgc >/dev/null 2>&1 || true
  done
}
cleanup() {
  reset_clocks
  sudo -n rm -rf -- "${temporary_dir}" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

cd "${repo_root}"
mkdir -p "${result_dir}/workers"
{
  printf 'slurm_job_id=%s\n' "${SLURM_JOB_ID}"
  printf 'slurm_job_gpus=%s\n' "${SLURM_JOB_GPUS:-unknown}"
  printf 'cuda_visible_devices_at_entry=%s\n' "${CUDA_VISIBLE_DEVICES:-unknown}"
  scontrol show job "${SLURM_JOB_ID}"
  nvidia-smi --query-gpu=index,name,pci.bus_id,uuid,power.limit,enforced.power.limit \
    --format=csv,noheader
} >"${result_dir}/allocation.txt"

processes_before=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader)
if [[ -n ${processes_before} ]]; then
  echo "exclusive allocation contains an existing GPU process" >&2
  exit 1
fi

run_point() {
  local physical_gpu=$1
  local operation=$2
  local frequency=$3
  local suffix="${operation}_f${frequency}_gpu${physical_gpu}"
  local telemetry_file="${temporary_dir}/${suffix}.telemetry.csv"
  local fields="timestamp,index,pstate,clocks.current.graphics,clocks.current.sm,power.draw.instant,power.draw.average,power.limit,enforced.power.limit,temperature.gpu,clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown"

  nvidia-smi -i "${physical_gpu}" \
    --query-gpu="${fields}" \
    --format=csv,noheader,nounits \
    --loop-ms=100 \
    --filename="${telemetry_file}" &
  local sampler_pid=$!
  sleep 0.2
  set +e
  sudo -n env \
    CUDA_VISIBLE_DEVICES="${physical_gpu}" \
    LD_LIBRARY_PATH="${library_path}" \
    "${profiler}" \
      --operator "${operation}" \
      --device 0 \
      --frequency-mhz "${frequency}" \
      --warmup 5 \
      --latency-samples 25 \
      --energy-batches 5 \
      --target-batch-ms 500 \
      --output "${temporary_dir}/${suffix}.csv" \
      >"${temporary_dir}/${suffix}.stdout.log" \
      2>"${temporary_dir}/${suffix}.stderr.log"
  local profiler_status=$?
  set -e
  kill "${sampler_pid}" >/dev/null 2>&1 || true
  wait "${sampler_pid}" >/dev/null 2>&1 || true
  sudo -n nvidia-smi -i "${physical_gpu}" -rgc >/dev/null
  return "${profiler_status}"
}

worker_gnn() {
  for frequency in 1500 1755 2010 2265 2520; do
    run_point 0 GNN_GEMM "${frequency}"
  done
}
worker_dlrm() {
  for frequency in 1500 1755 2010 2265 2520; do
    run_point 1 DLRM_GEMM "${frequency}"
  done
}
worker_transformer_gemm() {
  for frequency in 1755 2010 2265 2520; do
    run_point 2 TRANSFORMER_GEMM "${frequency}"
  done
}
worker_transformer_qk() {
  for frequency in 2010 2265 2520; do
    run_point 3 TRANSFORMER_QK "${frequency}"
  done
}

worker_gnn &
pid_gnn=$!
worker_dlrm &
pid_dlrm=$!
worker_transformer_gemm &
pid_transformer_gemm=$!
worker_transformer_qk &
pid_transformer_qk=$!
wait "${pid_gnn}"
wait "${pid_dlrm}"
wait "${pid_transformer_gemm}"
wait "${pid_transformer_qk}"

reset_clocks
sudo -n chmod -R a+rX "${temporary_dir}"
cp -a "${temporary_dir}/." "${result_dir}/workers/"
echo EXCLUSIVE_CLOCK_DIAGNOSTIC_PASS >"${result_dir}/status.txt"
sudo -n rm -rf -- "${temporary_dir}"
trap - EXIT INT TERM
