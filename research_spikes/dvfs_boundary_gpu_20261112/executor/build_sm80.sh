#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
set -euo pipefail

# Explicit invocation only. Does not load modules, upload, submit, or run a GPU.
# Usage: bash build_sm80.sh /absolute/cccl/root /absolute/NEW_BUILD_DIR
[[ $# == 2 ]] || { echo 'usage: build_sm80.sh CCCL_ROOT NEW_BUILD_DIR' >&2; exit 2; }
cccl_root=$(cd "$1" && pwd)
build_dir=$2
source_dir=$(cd "$(dirname "$0")" && pwd)
[[ ! -e "$build_dir" ]] || { echo 'build directory already exists' >&2; exit 2; }
mkdir -p "$build_dir"
compiler=${CUDACXX:-nvcc}
compiler_path=$(command -v "$compiler")
cuda_root=${CUDA_ROOT:-$(dirname "$(dirname "$compiler_path")")}
flags=(-std=c++20 -O3 --fmad=false --expt-relaxed-constexpr --extended-lambda -gencode arch=compute_80,code=sm_80
  -I"$cccl_root/cudax/include" -I"$cccl_root/libcudacxx/include" -I"$cccl_root/thrust" -I"$cccl_root/cub"
  -I"${NVML_INCLUDE_DIR:-$cuda_root/include}" -L"$cuda_root/lib64" -L"$cuda_root/lib64/stubs" -Xcompiler=-pthread)
if [[ -n ${CUDAHOSTCXX:-} ]]; then flags+=(-ccbin "$CUDAHOSTCXX"); fi
if [[ -n ${NVML_LIBRARY_DIR:-} ]]; then flags+=(-L"$NVML_LIBRARY_DIR"); fi
printf 'compiler=%s\ncuda_root=%s\nsource_dir=%s\ncccl_root=%s\n' \
  "$compiler_path" "$cuda_root" "$source_dir" "$cccl_root" > "$build_dir/build_config.txt"
printf '%q ' "${flags[@]}" >> "$build_dir/build_config.txt"
printf '\n' >> "$build_dir/build_config.txt"
"$compiler" --version > "$build_dir/nvcc_version.txt"
"$compiler" "${flags[@]}" \
  "$source_dir/phase_boundary.cu" -lcublas -lcusparse -lnvidia-ml -lcuda -Xcompiler=-pthread \
  -M -o "$build_dir/dependencies.d" > "$build_dir/dependency.log" 2>&1
"$compiler" "${flags[@]}" \
  "$source_dir/phase_boundary.cu" -lcublas -lcusparse -lnvidia-ml -lcuda -Xcompiler=-pthread \
  -o "$build_dir/phase_boundary" > "$build_dir/compile.log" 2>&1
sha256sum "$source_dir/phase_boundary.cu" "$build_dir/phase_boundary" > "$build_dir/hashes.txt"
echo 'COMPILED_ONLY_NOT_GPU_VALIDATED'
