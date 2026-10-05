#!/usr/bin/env bash

#SBATCH --job-name=gnn-dlrm-dag
#SBATCH --partition=long
#SBATCH --nodelist=uranus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/gnn_dlrm_full_dag/results/full-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/gnn_dlrm_full_dag/results/full-%j.stderr.log

set -euo pipefail

repo_root=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
study_dir="${repo_root}/research_spikes/gnn_dlrm_full_dag"
result_dir="${study_dir}/results/full_${SLURM_JOB_ID}"

mkdir -p "${result_dir}"
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env

{
  echo "job_id=${SLURM_JOB_ID}"
  echo "node_list=${SLURM_JOB_NODELIST}"
  echo "slurm_job_gres=${SLURM_JOB_GPUS:-unset}"
  nvidia-smi --query-gpu=index,name,pci.bus_id,uuid,power.limit,enforced.power.limit --format=csv,noheader
} >"${result_dir}/allocation.txt"

processes_before=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader)
if [[ -n ${processes_before} ]]; then
  echo "exclusive allocation contains an existing GPU process" >&2
  printf '%s\n' "${processes_before}" >&2
  exit 1
fi

bash "${repo_root}/research_spikes/cholesky_phase3b/scripts/audit_uranus_p2p.sh" \
  "${repo_root}/research_spikes/cholesky_phase3b/build-minerva" \
  "${result_dir}/p2p_audit"

bash "${study_dir}/scripts/run_full_dag_plans.sh" "${result_dir}/plans"
