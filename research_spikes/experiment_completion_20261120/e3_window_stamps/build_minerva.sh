#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# E3 window stamps, 2026-11-21: build on the Minerva login node with the exact commands of
# cholesky_phase3b/build-minerva-qr (ninja -t commands planned_cholesky, built 2026-10-31, binary 392942367a1d...).
#   base/      the UNMODIFIED shared source (read only), to test whether a rebuild today reproduces the frozen binary
#   winstamp/  src/planned_cholesky_winstamp.cu (base + make_window_stamps_patch.py)
# Only the source path and the output directory differ from the frozen build. Nothing existing is written.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=/data/users/chjing/cccl-cudastf-region-spike-d10a88a
env_prefix=/data/users/chjing/miniforge3/envs/cuda-env
FROZEN_SHA=392942367a1d9a7bfa0290016d07d905bb6f718831c6113caaca34447d93764e
build() { # build OUT_DIR SOURCE
  local out=$1 src=$2
  test ! -e "${out}" || { echo "refusing to overwrite ${out}" >&2; exit 2; }
  mkdir -p "${out}/CMakeFiles/planned_cholesky.dir/src"
  cd "${out}"
  "${env_prefix}/bin/nvcc" -forward-unknown-to-host-compiler -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CUDA -DTHRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_CPP \
    -I"${repo}/research_spikes/cholesky_phase3b/../cudastf_region_planner/test" -I"${repo}/lib/cmake/thrust/../../../thrust" \
    -I"${repo}/lib/cmake/libcudacxx/../../../libcudacxx/include" -I"${repo}/lib/cmake/cub/../../../cub" \
    -isystem "${repo}/cudax/include" -isystem "${env_prefix}/include" -O3 -DNDEBUG -std=c++20 \
    "--generate-code=arch=compute_89,code=[compute_89,sm_89]" --std=c++20 --expt-relaxed-constexpr --extended-lambda \
    -MD -MT CMakeFiles/planned_cholesky.dir/src/planned_cholesky.cu.o -MF CMakeFiles/planned_cholesky.dir/src/planned_cholesky.cu.o.d \
    -x cu -c "${src}" -o CMakeFiles/planned_cholesky.dir/src/planned_cholesky.cu.o
  /usr/bin/g++ -Wl,--dependency-file=CMakeFiles/planned_cholesky.dir/link.d CMakeFiles/planned_cholesky.dir/src/planned_cholesky.cu.o -o planned_cholesky \
    "${env_prefix}/lib/libcublas.so" "${env_prefix}/lib/stubs/libcuda.so" "${env_prefix}/lib/libcudart.so" "${env_prefix}/lib/libcusolver.so" \
    "${env_prefix}/lib/stubs/libnvidia-ml.so" -ldl /usr/lib/x86_64-linux-gnu/librt.a "${env_prefix}/lib/libcublas.so" "${env_prefix}/lib/libculibos.a" \
    "${env_prefix}/lib/libcublasLt.so" "${env_prefix}/lib/libcusparse.so" "${env_prefix}/lib/libnvJitLink.so" -lcudadevrt -lcudart_static -lrt -lpthread -ldl \
    -L"${env_prefix}/lib/stubs" -L"${env_prefix}/lib"
  sha256sum planned_cholesky
  cd "${here}"
}
{
  echo "date_utc=$(date -u +%FT%TZ) host=$(hostname)"
  "${env_prefix}/bin/nvcc" --version | tail -2; /usr/bin/g++ --version | head -1
  echo "base_source_sha256=$(sha256sum "${repo}/research_spikes/cholesky_phase3b/src/planned_cholesky.cu" | cut -d' ' -f1)"
  echo "winstamp_source_sha256=$(sha256sum "${here}/src/planned_cholesky_winstamp.cu" | cut -d' ' -f1)"
  echo "== base rebuild"; time build "${here}/build/base" "${repo}/research_spikes/cholesky_phase3b/src/planned_cholesky.cu"
  base_sha=$(sha256sum "${here}/build/base/planned_cholesky" | cut -d' ' -f1)
  echo "base_rebuild_equals_frozen=$([[ ${base_sha} == "${FROZEN_SHA}" ]] && echo yes || echo no)"
  echo "== winstamp build"; time build "${here}/build/winstamp" "${here}/src/planned_cholesky_winstamp.cu"
} 2>&1
