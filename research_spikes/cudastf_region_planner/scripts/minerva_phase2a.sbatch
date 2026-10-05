#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#SBATCH --job-name=cudastf-phase2a
#SBATCH --partition=short
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:L40s:1
#SBATCH --output=minerva-phase2a-%j.stdout.log
#SBATCH --error=minerva-phase2a-%j.stderr.log

set -euo pipefail

readonly spike_dir="${SLURM_SUBMIT_DIR}"
readonly cccl_dir="$(cd "${spike_dir}/../.." && pwd)"
readonly build_dir="${spike_dir}/build-minerva"
readonly results_dir="${spike_dir}/results/minerva_${SLURM_JOB_ID}"
readonly conda_init="${MINERVA_CONDA_INIT:-/data/users/chjing/miniforge3/etc/profile.d/conda.sh}"
readonly conda_env="${MINERVA_CONDA_ENV:-cuda-env}"
readonly cmake_bin_dir="${cccl_dir}/.minerva-tools/cmake/data/bin"

source "${conda_init}"
conda activate "${conda_env}"
export PATH="${cmake_bin_dir}:${PATH}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi -L

BUILD_DIR="${build_dir}" CUDA_ARCHITECTURES=89 ./scripts/build.sh Release
BUILD_DIR="${build_dir}" RESULTS_DIR="${results_dir}" ./scripts/run.sh
