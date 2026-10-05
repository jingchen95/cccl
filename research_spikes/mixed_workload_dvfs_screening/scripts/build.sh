#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
study_dir=$(cd -- "${script_dir}/.." && pwd)
build_dir=${1:-"${study_dir}/build-minerva"}

cmake -S "${study_dir}" -B "${build_dir}" -G Ninja \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "${build_dir}" --target mixed_operator_profiler -j 4
