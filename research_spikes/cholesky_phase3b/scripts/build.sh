#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
phase3b_dir=$(cd -- "${script_dir}/.." && pwd)
build_dir=${1:-"${phase3b_dir}/build-minerva"}

cmake -S "${phase3b_dir}" -B "${build_dir}" -G Ninja -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "${build_dir}" --target \
  cholesky_graph_capture_smoke \
  cholesky_task_profiler \
  cholesky_transfer_profiler \
  cholesky_p2p_audit \
  phase3b_plan_evaluator \
  planned_cholesky \
  -j 4
