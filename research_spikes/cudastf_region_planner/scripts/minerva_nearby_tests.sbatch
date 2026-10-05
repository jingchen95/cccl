#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#SBATCH --job-name=cudastf-nearby
#SBATCH --partition=short
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --gres=gpu:L40s:1
#SBATCH --output=minerva-nearby-%j.stdout.log
#SBATCH --error=minerva-nearby-%j.stderr.log

set -euo pipefail

if [[ -x "${SLURM_SUBMIT_DIR}/scripts/build.sh" ]]; then
  readonly spike_dir="${SLURM_SUBMIT_DIR}"
else
  readonly spike_dir="${SLURM_SUBMIT_DIR}/research_spikes/cudastf_region_planner"
fi
readonly cccl_dir="$(cd "${spike_dir}/../.." && pwd)"
readonly conda_init="${MINERVA_CONDA_INIT:-/data/users/chjing/miniforge3/etc/profile.d/conda.sh}"
readonly conda_env="${MINERVA_CONDA_ENV:-cuda-env}"
readonly cmake_bin_dir="${cccl_dir}/.minerva-tools/cmake/data/bin"
readonly cmake_options="\
-DCMAKE_CUDA_ARCHITECTURES=89 \
-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/c++ \
-DCMAKE_CUDA_FLAGS=-I${cccl_dir}/cudax/include \
-DCCCL_ENABLE_WERROR=OFF \
-Dcudax_ENABLE_CUDASTF_CODE_GENERATION=OFF \
-Dcudax_ENABLE_NCCL=OFF"

source "${conda_init}"
conda activate "${conda_env}"
export PATH="${cmake_bin_dir}:${PATH}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export CCCL_BUILD_INFIX=phase2d-nearby-source
export CXX=/usr/bin/c++
export CUDAHOSTCXX=/usr/bin/c++

cd "${cccl_dir}"
ci/util/build_and_test_targets.sh \
  --preset cudax-cpp20 \
  --cmake-options "${cmake_options}" \
  --build-targets "cudax.test.stf.graph.graph_ctx_low_level cudax.test.stf.graph.static_graph_ctx" \
  --ctest-targets '^cudax.test.stf.graph.graph_ctx_low_level$ ^cudax.test.stf.graph.static_graph_ctx$'
