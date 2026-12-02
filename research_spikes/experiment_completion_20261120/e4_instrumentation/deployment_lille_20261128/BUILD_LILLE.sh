#!/bin/bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
module load cuda-toolkit/12.9.1 cmake/4.1.3 ninja/1.13.2
toolkit=$(dirname "$(dirname "$(command -v nvcc)")")
headers="$HOME/g5k/cccl_headers"
{
  date -u +%FT%TZ
  nvcc --version
  sha256sum "$headers/cudax/include/cuda/experimental/stf.cuh" "$headers/cudax/include/cuda/experimental/__stf/graph/planned_graph_ctx.cuh"
  cmake -S . -B prepared_build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCCCL_SOURCE_DIR="$headers" \
    -DE4_QR_HEADER_OVERLAY="$(realpath ../qr_headers)" -DCMAKE_BUILD_RPATH="$toolkit/lib64"
  cmake --build prepared_build --target qr_phase_probe gcn_phase_probe -j 2
  (cd prepared_build && sha256sum qr_phase_probe gcn_phase_probe | tee binaries.sha256)
  bash -n chuc_e4_probe.oar
  python3 -B run_probe.py data prepared_build build_preview
  for executable in prepared_build/{qr_phase_probe,gcn_phase_probe}; do
    ldd "$executable"
    missing=$(ldd "$executable" | awk '/not found/ && !/libcuda[.]so|libnvidia-ml[.]so/ {print}')
    test -z "$missing" || { printf "%s\n" "$missing" >&2; exit 4; }
  done
} 2>&1 | tee build_lille.log
