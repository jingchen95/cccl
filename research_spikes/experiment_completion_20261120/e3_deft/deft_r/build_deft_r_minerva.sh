#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# DEFT-R build (2026-11-28), Minerva login node. Runs the EXACT three commands that built the 281793 DEFT binary
# (original_build_commands.txt = `ninja -t commands cudax.cpp17.example.stf.linear_algebra.07-cholesky` in
# DEFT_paper_071de88/build-smoke, binary bdb1bd66...) in a NEW build directory, with one change: the overlay include
# directory (DEFT-R scheduler.cuh + deft_r_contention.cuh) is placed before DEFT's cudax/include. The DEFT tree itself
# is only read. 07-cholesky.cu, the CCCL headers and all flags are unchanged.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
deft=/data/users/chjing/DEFT_paper_071de88
out="${here}/build"
test ! -e "${out}" || { echo "refusing to overwrite ${out}" >&2; exit 2; }
source /data/users/chjing/miniforge3/etc/profile.d/conda.sh
conda activate cuda-env
[[ $(sha256sum "${deft}/cudax/include/cuda/experimental/__stf/internal/scheduler.cuh" | cut -d' ' -f1) == facb4f5e8ba93212c399b84e3ea875caa3f1b5ba51aa45f958c8492a508e6660 ]] || { echo "DEFT base scheduler.cuh changed" >&2; exit 3; }
[[ $(sha256sum "${deft}/cudax/examples/stf/linear_algebra/07-cholesky.cu" | cut -d' ' -f1) == eafaca10887229b6e16df18e5d4a3e5d2889e6a951975bb148efd1c9dc8e5f80 ]] || { echo "07-cholesky.cu changed" >&2; exit 3; }
mkdir -p "${out}/cudax/examples/stf/CMakeFiles/cudax.cpp17.example.stf.linear_algebra.07-cholesky.dir/linear_algebra" \
         "${out}/CMakeFiles/cudax.cpp17.example.stf.linear_algebra.07-cholesky.dir" "${out}/bin"
cd "${out}"
{
  echo "date_utc=$(date -u +%FT%TZ) host=$(hostname)"
  nvcc --version | tail -2
  echo "overlay scheduler.cuh $(sha256sum "${here}/overlay/cuda/experimental/__stf/internal/scheduler.cuh" | cut -d' ' -f1)"
  echo "overlay deft_r_contention.cuh $(sha256sum "${here}/overlay/cuda/experimental/__stf/internal/deft_r_contention.cuh" | cut -d' ' -f1)"
  n=0
  while IFS= read -r cmd; do
    n=$((n + 1))
    cmd=${cmd//"-I${deft}/cudax/include"/"-I${here}/overlay -I${deft}/cudax/include"}
    echo "== command ${n}"; echo "${cmd}"
    ( time bash -c "${cmd}" ) 2>&1
  done < "${here}/original_build_commands.txt"
  [[ ${n} == 3 ]] || { echo "expected 3 commands, got ${n}"; exit 4; }
  echo "binary_sha256=$(sha256sum bin/cudax.cpp17.example.stf.linear_algebra.07-cholesky | cut -d' ' -f1)"
} 2>&1
