#!/usr/bin/env bash

#SBATCH --job-name=dlrm-p2p
#SBATCH --partition=long
#SBATCH --nodelist=uranus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/gnn_dlrm_full_dag/results/dlrm-p2p-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/gnn_dlrm_full_dag/results/dlrm-p2p-%j.stderr.log

set -euo pipefail
repo_root=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
study_dir="${repo_root}/research_spikes/gnn_dlrm_full_dag"
result_dir="${study_dir}/results/dlrm_p2p_${SLURM_JOB_ID}"
mkdir -p "${result_dir}"
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
nvidia-smi --query-gpu=index,name,pci.bus_id,uuid,power.limit,enforced.power.limit --format=csv,noheader >"${result_dir}/allocation.csv"
processes_before=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader)
if [[ -n ${processes_before} ]]; then
  echo "exclusive allocation contains an existing GPU process" >&2
  printf '%s\n' "${processes_before}" >&2
  exit 1
fi
bash "${repo_root}/research_spikes/cholesky_phase3b/scripts/audit_uranus_p2p.sh" \
  "${repo_root}/research_spikes/cholesky_phase3b/build-minerva" "${result_dir}/p2p_audit"
bash "${study_dir}/scripts/profile_dlrm_p2p_curve.sh" "${result_dir}/curve"
echo PASS >"${result_dir}/status.txt"
