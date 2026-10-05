#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

readonly script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly spike_dir="$(cd "${script_dir}/.." && pwd)"
readonly cccl_dir="$(cd "${spike_dir}/../.." && pwd)"
readonly build_dir="${BUILD_DIR:-${spike_dir}/build}"
readonly build_type="${1:-Release}"
readonly cuda_architectures="${CUDA_ARCHITECTURES:-native}"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "error: nvcc was not found in PATH" >&2
  exit 1
fi

mkdir -p "${build_dir}"
{
  echo "CCCL_SOURCE_DIR=${cccl_dir}"
  echo "CCCL_COMMIT=$(git -C "${cccl_dir}" rev-parse HEAD)"
  echo "CCCL_STATUS_BEGIN"
  git -C "${cccl_dir}" status --short
  echo "CCCL_STATUS_END"
  echo "BUILD_TYPE=${build_type}"
  echo "CUDA_ARCHITECTURES=${cuda_architectures}"
  echo "NVCC=$(command -v nvcc)"
  nvcc --version
  echo "HOST_COMPILER=${CXX:-c++}"
  "${CXX:-c++}" --version 2>&1 | sed -n '1,2p'
  cmake --version | sed -n '1p'
} | tee "${build_dir}/build_metadata.txt"

cmake \
  -S "${spike_dir}" \
  -B "${build_dir}" \
  -G Ninja \
  -DCCCL_SOURCE_DIR="${cccl_dir}" \
  -DCMAKE_BUILD_TYPE="${build_type}" \
  -DCMAKE_CUDA_ARCHITECTURES="${cuda_architectures}"

cmake --build "${build_dir}" --target \
  region_planner_validation \
  native_multidevice_graph_control \
  phase3a_oracle_validation \
  phase3a_logical_dag_adapter_validation

echo "Built region planner validation targets in ${build_dir}"
