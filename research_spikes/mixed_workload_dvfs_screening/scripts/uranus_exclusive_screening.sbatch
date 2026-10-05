#!/usr/bin/env bash

#SBATCH --job-name=mixed-dvfs
#SBATCH --partition=debug
#SBATCH --nodelist=uranus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/mixed_workload_dvfs_screening/results/slurm-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/mixed_workload_dvfs_screening/results/slurm-%j.stderr.log

set -euo pipefail

repo_root=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
study_dir="${repo_root}/research_spikes/mixed_workload_dvfs_screening"
result_dir="${study_dir}/results/exclusive_${SLURM_JOB_ID}"

reset_clocks() {
  for physical_gpu in 0 1 2 3; do
    sudo -n nvidia-smi -i "${physical_gpu}" -rgc >/dev/null 2>&1 || true
  done
}
trap reset_clocks EXIT INT TERM

cd "${repo_root}"
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
mkdir -p "${result_dir}"

{
  printf 'slurm_job_id=%s\n' "${SLURM_JOB_ID}"
  printf 'slurm_job_node=%s\n' "${SLURMD_NODENAME:-unknown}"
  printf 'slurm_job_gpus=%s\n' "${SLURM_JOB_GPUS:-unknown}"
  printf 'cuda_visible_devices_at_entry=%s\n' "${CUDA_VISIBLE_DEVICES:-unknown}"
  scontrol show job "${SLURM_JOB_ID}"
  nvidia-smi --query-gpu=index,name,pci.bus_id,uuid --format=csv,noheader
} >"${result_dir}/allocation.txt"

allocated_gpu_count=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
if [[ ${allocated_gpu_count} -ne 4 ]]; then
  echo "expected all four Uranus GPUs, found ${allocated_gpu_count}" >&2
  exit 1
fi

processes_before=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader)
if [[ -n ${processes_before} ]]; then
  printf '%s\n' "${processes_before}" >"${result_dir}/unexpected_processes_before.txt"
  echo "exclusive allocation contains an existing GPU process" >&2
  exit 1
fi

bash "${study_dir}/scripts/build.sh"
export SCREEN_PHYSICAL_GPUS=0,1,2,3
bash "${study_dir}/scripts/run_profiles.sh" full "${result_dir}"

processes_after=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader)
if [[ -n ${processes_after} ]]; then
  printf '%s\n' "${processes_after}" >"${result_dir}/unexpected_processes_after.txt"
  echo "GPU process remained after the sweep" >&2
  exit 1
fi

reset_clocks
nvidia-smi --query-gpu=index,clocks.current.graphics --format=csv,noheader \
  >"${result_dir}/clocks_after_reset.csv"
echo EXCLUSIVE_SCREENING_PASS >"${result_dir}/exclusive_status.txt"
trap - EXIT INT TERM
