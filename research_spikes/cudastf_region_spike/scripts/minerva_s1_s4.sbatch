#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#SBATCH --job-name=cudastf-s1-s4
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:L40s:2
#SBATCH --output=minerva-s1-s4-%j.stdout.log
#SBATCH --error=minerva-s1-s4-%j.stderr.log

set -euo pipefail

readonly spike_dir="${SLURM_SUBMIT_DIR}"
readonly cccl_dir="$(cd "${spike_dir}/../.." && pwd)"
readonly build_dir="${spike_dir}/build-minerva-conda"
readonly conda_init="${MINERVA_CONDA_INIT:-/data/users/chjing/miniforge3/etc/profile.d/conda.sh}"
readonly conda_env="${MINERVA_CONDA_ENV:-cuda-env}"
readonly cmake_bin_dir="${cccl_dir}/.minerva-tools/cmake/data/bin"

if [[ ! -f "${conda_init}" ]]; then
  echo "Conda initialization script not found: ${conda_init}" >&2
  exit 1
fi
if [[ ! -x "${cmake_bin_dir}/cmake" ]]; then
  echo "Private CMake installation not found: ${cmake_bin_dir}/cmake" >&2
  exit 1
fi

echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi -L

source "${conda_init}"
conda activate "${conda_env}"
export PATH="${cmake_bin_dir}:${PATH}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

echo "NVCC=$(command -v nvcc)"
echo "CMAKE=$(command -v cmake)"
echo "NINJA=$(command -v ninja)"

BUILD_DIR="${build_dir}" CUDA_ARCHITECTURES=89 ./scripts/build.sh Release
./scripts/run_spike.sh \
  --build-dir "${build_dir}" \
  --device-a 0 \
  --device-b 1 \
  --repetitions 20
./scripts/package_results.sh
