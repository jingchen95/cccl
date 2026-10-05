#!/usr/bin/env bash

#SBATCH --job-name=mixed-spotcheck
#SBATCH --partition=debug
#SBATCH --nodelist=uranus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/mixed_workload_dvfs_screening/results/spotcheck-slurm-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/mixed_workload_dvfs_screening/results/spotcheck-slurm-%j.stderr.log

set -euo pipefail

repo_root=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
study_dir="${repo_root}/research_spikes/mixed_workload_dvfs_screening"
result_dir="${study_dir}/results/spotcheck_${SLURM_JOB_ID}"
profiler="${study_dir}/build-minerva/mixed_operator_profiler"
library_path=/data/users/chjing/miniforge3/envs/cuda-env/lib:/lib/x86_64-linux-gnu
temporary_dir=$(sudo -n mktemp -d /tmp/mixed_dvfs_spotcheck.XXXXXX)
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
printf 'slurm_job_id=%s\nslurm_job_gpus=%s\ncuda_visible_devices_at_entry=%s\n' \
  "${SLURM_JOB_ID}" "${SLURM_JOB_GPUS:-unknown}" "${CUDA_VISIBLE_DEVICES:-unknown}" \
  >"${result_dir}/allocation.txt"

processes_before=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader)
if [[ -n ${processes_before} ]]; then
  echo "exclusive allocation contains an existing GPU process" >&2
  exit 1
fi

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
frequencies=(720 1500 720 1755 2010 975 975 975)
physical_gpus=(1 0 3 2 1 0 3 2)

for index in "${!operators[@]}"; do
  operation=${operators[index]}
  frequency=${frequencies[index]}
  physical_gpu=${physical_gpus[index]}
  suffix="${operation}_f${frequency}_gpu${physical_gpu}"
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
  sudo -n nvidia-smi -i "${physical_gpu}" -rgc >/dev/null
done

reset_clocks
sudo -n chmod -R a+rX "${temporary_dir}"
cp -a "${temporary_dir}/." "${result_dir}/workers/"
echo EXCLUSIVE_SPOTCHECK_PASS >"${result_dir}/status.txt"
sudo -n rm -rf -- "${temporary_dir}"
trap - EXIT INT TERM
