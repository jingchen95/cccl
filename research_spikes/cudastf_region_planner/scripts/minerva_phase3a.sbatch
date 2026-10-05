#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#SBATCH --job-name=cudastf-phase3a
#SBATCH --partition=short
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=minerva-phase3a-%j.stdout.log
#SBATCH --error=minerva-phase3a-%j.stderr.log

set -euo pipefail

if [[ -x "${SLURM_SUBMIT_DIR}/scripts/build.sh" ]]; then
  readonly spike_dir="${SLURM_SUBMIT_DIR}"
else
  readonly spike_dir="${SLURM_SUBMIT_DIR}/research_spikes/cudastf_region_planner"
fi
readonly cccl_dir="$(cd "${spike_dir}/../.." && pwd)"
readonly build_dir="${spike_dir}/build-minerva-phase3a"
readonly results_dir="${spike_dir}/results/minerva_phase3a_${SLURM_JOB_ID}"
readonly conda_init="${MINERVA_CONDA_INIT:-/data/users/chjing/miniforge3/etc/profile.d/conda.sh}"
readonly conda_env="${MINERVA_CONDA_ENV:-cuda-env}"
readonly cmake_bin_dir="${cccl_dir}/.minerva-tools/cmake/data/bin"

source "${conda_init}"
conda activate "${conda_env}"
export PATH="${cmake_bin_dir}:${PATH}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST}"

cd "${spike_dir}"
BUILD_DIR="${build_dir}" CUDA_ARCHITECTURES=89 ./scripts/build.sh Release
mkdir -p "${results_dir}"
{
  echo "CCCL_COMMIT=$(git -C "${cccl_dir}" rev-parse HEAD)"
  echo "HOSTNAME=$(hostname -s)"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
  sed -n '1,200p' "${build_dir}/build_metadata.txt"
} >"${results_dir}/environment.txt"

BUILD_DIR="${build_dir}" RESULTS_DIR="${results_dir}" ./scripts/run_phase3a.sh
