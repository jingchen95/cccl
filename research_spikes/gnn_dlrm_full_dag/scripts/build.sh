#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
study_dir=$(cd -- "${script_dir}/.." && pwd)
repo_root=$(cd -- "${study_dir}/../.." && pwd)
build_dir="${study_dir}/build-minerva"

cmake -S "${study_dir}" -B "${build_dir}" -GNinja \
  -DCCCL_SOURCE_DIR="${repo_root}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "${build_dir}" --target planned_mixed_dags -j 4
