#!/usr/bin/env bash

#SBATCH --job-name=full-dag-smoke
#SBATCH --partition=long
#SBATCH --nodelist=uranus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/gnn_dlrm_full_dag/results/smoke-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/gnn_dlrm_full_dag/results/smoke-%j.stderr.log

set -euo pipefail

repo_root=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
study_dir="${repo_root}/research_spikes/gnn_dlrm_full_dag"
result_dir="${study_dir}/results/smoke_${SLURM_JOB_ID}"
library_path=/data/users/chjing/miniforge3/envs/cuda-env/lib:/lib/x86_64-linux-gnu

mkdir -p "${result_dir}"
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env

reset_clocks() {
  sudo -n nvidia-smi -i 0,1,2,3 -rgc >/dev/null 2>&1 || true
}
trap reset_clocks EXIT INT TERM

{
  echo "job_id=${SLURM_JOB_ID}"
  echo "node_list=${SLURM_JOB_NODELIST}"
  echo "exclusive=${SLURM_JOB_ID:+true}"
  nvidia-smi --query-gpu=index,name,pci.bus_id,uuid,power.limit --format=csv,noheader
} >"${result_dir}/allocation.txt"

bash "${repo_root}/research_spikes/cholesky_phase3b/scripts/audit_uranus_p2p.sh" \
  "${repo_root}/research_spikes/cholesky_phase3b/build-minerva" \
  "${result_dir}/p2p_audit"

run_smoke() {
  local workload=$1
  local plan=$2
  local temporary_dir
  local destination="${result_dir}/${workload}"
  temporary_dir=$(sudo -n mktemp -d "/tmp/full_dag_smoke_${workload}.XXXXXX")
  mkdir -p "${destination}"
  sudo -n env \
    CUDA_VISIBLE_DEVICES=0,1,2,3 \
    LD_LIBRARY_PATH="${library_path}" \
    "${study_dir}/build-minerva/planned_mixed_dags" \
      --workload "${workload}" \
      --plan "${study_dir}/plans/${workload}/${plan}.csv" \
      --results-dir "${temporary_dir}" \
      --transport direct \
      --warmup 0 \
      --repetitions 2 \
      --verify
  sudo -n chmod -R a+rX "${temporary_dir}"
  cp -a "${temporary_dir}/." "${destination}/"
  sudo -n rm -rf -- "${temporary_dir}"
  reset_clocks
}

run_smoke gnn task_level_g4_heterogeneous
run_smoke dlrm task_level_g4_heterogeneous

echo PASS >"${result_dir}/status.txt"
reset_clocks
trap - EXIT INT TERM
