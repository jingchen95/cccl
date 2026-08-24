#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 OUTPUT_DIR" >&2
  exit 2
fi

output_dir=$1
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
phase3b_dir=$(cd -- "${script_dir}/.." && pwd)
cccl_dir=$(cd -- "${phase3b_dir}/../.." && pwd)
planner_dir="${cccl_dir}/research_spikes/cudastf_region_planner"
planner_build="${planner_dir}/build-minerva"
library_path="${CONDA_PREFIX:-/data/users/chjing/miniforge3/envs/cuda-env}/lib:/lib/x86_64-linux-gnu"

mkdir -p "${output_dir}"
BUILD_DIR="${planner_build}" CUDA_ARCHITECTURES=89 \
  "${planner_dir}/scripts/build.sh" Release >"${output_dir}/build.stdout.log" 2>"${output_dir}/build.stderr.log"

temporary_dir=$(sudo -n mktemp -d /tmp/phase3b_extended_regressions.XXXXXX)
sudo -n chmod a+rwx "${temporary_dir}"
reset_clocks() {
  sudo -n nvidia-smi -i 0,1 -rgc >/dev/null 2>&1 || true
}
cleanup() {
  reset_clocks
  sudo -n chmod -R a+rX "${temporary_dir}" >/dev/null 2>&1 || true
  cp -a "${temporary_dir}/." "${output_dir}/" >/dev/null 2>&1 || true
  sudo -n rm -rf -- "${temporary_dir}" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

sudo -n env \
  CUDA_VISIBLE_DEVICES=0,1 \
  LD_LIBRARY_PATH="${library_path}" \
  BUILD_DIR="${planner_build}" \
  RESULTS_DIR="${temporary_dir}/phase2a_to_2d" \
  DEVICE_A=0 \
  DEVICE_B=1 \
  HIGH_CLOCK_MHZ=2520 \
  LOW_CLOCK_MHZ=2010 \
  "${planner_dir}/scripts/run.sh"

sudo -n env \
  CUDA_VISIBLE_DEVICES=0,1 \
  LD_LIBRARY_PATH="${library_path}" \
  BUILD_DIR="${planner_build}" \
  RESULTS_DIR="${temporary_dir}/phase3a" \
  "${planner_dir}/scripts/run_phase3a.sh"

sudo -n env \
  CUDA_VISIBLE_DEVICES=0 \
  LD_LIBRARY_PATH="${library_path}" \
  "${phase3b_dir}/build-minerva/cholesky_graph_capture_smoke" \
  >"${temporary_dir}/cholesky_graph_capture_smoke.stdout.log" \
  2>"${temporary_dir}/cholesky_graph_capture_smoke.stderr.log"

cleanup
trap - EXIT INT TERM
