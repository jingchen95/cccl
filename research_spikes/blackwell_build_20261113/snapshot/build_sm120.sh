#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Compile-only sm_120 build of the snapshot's planned_cholesky (never runs the binary, loads no module, submits nothing).
# Flags match the cholesky_phase3b CMake Release target (planned_cholesky: -O3 -DNDEBUG --std=c++20
# --expt-relaxed-constexpr --extended-lambda; CMAKE_CUDA_ARCHITECTURES=120 -> sm_120 SASS + compute_120 PTX; build RPATH
# to the toolkit library directory, as planned_gcn_stf/deploy_g5k.sh) with the CCCL include directories made explicit.
#   usage: bash build_sm120.sh NEW_BUILD_DIR      (run inside the extracted snapshot; nvcc from the loaded module)
set -euo pipefail
[[ $# == 1 ]] || { echo 'usage: build_sm120.sh NEW_BUILD_DIR' >&2; exit 2; }
root=$(cd "$(dirname "$0")" && pwd)
build_dir=$1
[[ ! -e "$build_dir" ]] || { echo 'build directory already exists' >&2; exit 2; }
mkdir -p "$build_dir"
build_dir=$(cd "$build_dir" && pwd)
compiler_path=$(command -v nvcc)
cuda_root=$(dirname "$(dirname "$compiler_path")")
libdir=$(ls -d "$cuda_root"/lib64 2>/dev/null || ls -d "$cuda_root"/lib)
flags=(-std=c++20 -O3 -DNDEBUG --expt-relaxed-constexpr --extended-lambda
  -gencode 'arch=compute_120,code=[sm_120,compute_120]'
  -I"$root/local_include" -I"$root/cccl/cudax/include" -I"$root/cccl/libcudacxx/include" -I"$root/cccl/cub" -I"$root/cccl/thrust"
  -I"$cuda_root/include")
link=(-L"$libdir" -L"$libdir/stubs" -lcublas -lcusolver -lcuda -lnvidia-ml -Xcompiler=-pthread -ldl -lrt -Xlinker "-rpath=$libdir")
{ printf 'compiler=%s\ncuda_root=%s\nlibdir=%s\nsnapshot_root=%s\n' "$compiler_path" "$cuda_root" "$libdir" "$root"
  printf 'compile_flags='; printf '%q ' "${flags[@]}"; printf '\nlink_flags='; printf '%q ' "${link[@]}"; printf '\n'; } > "$build_dir/build_config.txt"
nvcc --version > "$build_dir/nvcc_version.txt"
nvcc "${flags[@]}" "$root/src/planned_cholesky.cu" -M -o "$build_dir/dependencies.d" > "$build_dir/dependency.log" 2>&1
nvcc --dryrun "${flags[@]}" "$root/src/planned_cholesky.cu" "${link[@]}" -o "$build_dir/planned_cholesky" > "$build_dir/dryrun.log" 2>&1
nvcc "${flags[@]}" "$root/src/planned_cholesky.cu" "${link[@]}" -o "$build_dir/planned_cholesky" > "$build_dir/compile.log" 2>&1
sha256sum "$root/src/planned_cholesky.cu" "$build_dir/planned_cholesky" > "$build_dir/hashes.txt"
echo 'COMPILED_ONLY_NOT_GPU_VALIDATED'
