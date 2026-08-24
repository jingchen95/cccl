#!/usr/bin/env bash

#SBATCH --job-name=chol-same-size
#SBATCH --partition=long
#SBATCH --nodelist=uranus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:L40s:4
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --output=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/cholesky_phase3b/same_size/slurm-%j.stdout.log
#SBATCH --error=/data/users/chjing/cccl-cudastf-region-spike-d10a88a/research_spikes/cholesky_phase3b/same_size/slurm-%j.stderr.log

set -euo pipefail

repo_root=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
phase3b_dir="${repo_root}/research_spikes/cholesky_phase3b"

cd "${repo_root}"
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env

bash "${phase3b_dir}/scripts/run_same_size_scaling.sh" \
  "${phase3b_dir}/same_size/end_to_end"
