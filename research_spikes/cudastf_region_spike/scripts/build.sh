#!/usr/bin/env bash

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
spike_dir="$(cd "${script_dir}/.." && pwd)"
cccl_dir="$(cd "${spike_dir}/../.." && pwd)"
build_dir="${BUILD_DIR:-${spike_dir}/build}"
build_type="${1:-Release}"
cuda_architectures="${CUDA_ARCHITECTURES:-native}"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "error: nvcc was not found in PATH" >&2
  exit 1
fi

mkdir -p "${build_dir}"
metadata="${build_dir}/build_metadata.txt"
{
  echo "CCCL_SOURCE_DIR=${cccl_dir}"
  echo "CCCL_COMMIT=$(git -C "${cccl_dir}" rev-parse HEAD)"
  echo "CCCL_DESCRIBE=$(git -C "${cccl_dir}" describe --tags --always --dirty 2>/dev/null || true)"
  echo "BUILD_TYPE=${build_type}"
  echo "CUDA_ARCHITECTURES=${cuda_architectures}"
  echo "NVCC=$(command -v nvcc)"
  nvcc --version
  echo "HOST_COMPILER=${CXX:-c++}"
  "${CXX:-c++}" --version 2>&1 | sed -n '1,2p'
  cmake --version | sed -n '1p'
} | tee "${metadata}"

cmake \
  -S "${spike_dir}" \
  -B "${build_dir}" \
  -G Ninja \
  -DCCCL_SOURCE_DIR="${cccl_dir}" \
  -DCMAKE_BUILD_TYPE="${build_type}" \
  -DCMAKE_CUDA_ARCHITECTURES="${cuda_architectures}"

cmake --build "${build_dir}" --target \
  system_probe \
  s1_graph_visibility \
  s2_task_graph_mapping \
  s3_region_materialization \
  s4_placement_variants

echo "Built CUDASTF region spike in ${build_dir}"
