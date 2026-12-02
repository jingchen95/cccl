#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Explicit compile only for the operator profiler: does not load modules, upload, submit, or run a GPU.
# Same compiler conventions as executor/build_sm80.sh (--fmad=false fixes the generator rounding; library math is unchanged),
# without CUDASTF: the profiler needs only the CUDA toolkit, cuBLAS, cuSPARSE and NVML. The source sha256 is compiled into
# the binary (identity.txt) and every actual include dependency (-M) is hashed.
# Usage: bash build_sm80.sh /absolute/NEW_BUILD_DIR
set -euo pipefail
[[ $# == 1 ]] || { echo 'usage: build_sm80.sh NEW_BUILD_DIR' >&2; exit 2; }
build_dir=$1
source_dir=$(cd "$(dirname "$0")" && pwd)
[[ ! -e "$build_dir" ]] || { echo 'build directory already exists' >&2; exit 2; }
mkdir -p "$build_dir"
compiler=${CUDACXX:-nvcc}
compiler_path=$(command -v "$compiler")
cuda_root=${CUDA_ROOT:-$(dirname "$(dirname "$compiler_path")")}
source_sha=$(sha256sum "$source_dir/operator_profiler.cu" | cut -d' ' -f1)
flags=(-std=c++17 -O3 --fmad=false -gencode arch=compute_80,code=sm_80 "-DPROFILER_SOURCE_SHA256=\"$source_sha\""
  -I"${NVML_INCLUDE_DIR:-$cuda_root/include}" -L"$cuda_root/lib64" -L"$cuda_root/lib64/stubs" -Xcompiler=-pthread)
if [[ -n ${CUDAHOSTCXX:-} ]]; then flags+=(-ccbin "$CUDAHOSTCXX"); fi
if [[ -n ${NVML_LIBRARY_DIR:-} ]]; then flags+=(-L"$NVML_LIBRARY_DIR"); fi
# nvcc's actual host compiler: -ccbin when given, otherwise the `gcc` nvcc finds on the PATH it sets itself (nvcc.profile /
# the module may prepend another GCC than the shell's), resolved from nvcc's own --dryrun
"$compiler" "${flags[@]}" --dryrun "$source_dir/operator_profiler.cu" -o "$build_dir/dryrun_target" > "$build_dir/nvcc_dryrun.txt" 2>&1
nvcc_path=$(sed -n 's/^#\$ PATH=//p' "$build_dir/nvcc_dryrun.txt" | head -1)
host=${CUDAHOSTCXX:-$(PATH="$nvcc_path" command -v gcc)}
{ printf 'compiler=%s\ncuda_root=%s\nsource_dir=%s\nsource_sha256=%s\nhost_compiler=%s\nhost_compiler_version=%s\nflags=' \
    "$compiler_path" "$cuda_root" "$source_dir" "$source_sha" "$host" "$("$host" --version | head -1)"
  printf '%q ' "${flags[@]}"; printf '\n'; } > "$build_dir/build_config.txt"
"$compiler" --version > "$build_dir/nvcc_version.txt"
"$compiler" "${flags[@]}" "$source_dir/operator_profiler.cu" -M -o "$build_dir/dependencies.d" > "$build_dir/dependency.log" 2>&1
"$compiler" "${flags[@]}" "$source_dir/operator_profiler.cu" -lcublas -lcusparse -lnvidia-ml -Xcompiler=-pthread \
  -o "$build_dir/operator_profiler" > "$build_dir/compile.log" 2>&1
sha256sum "$source_dir/operator_profiler.cu" "$source_dir/build_sm80.sh" "$build_dir/operator_profiler" > "$build_dir/hashes.txt"
python3 - "$build_dir" <<'PY'
import hashlib, json, shlex, sys
from pathlib import Path
base = Path(sys.argv[1])
text = (base / "dependencies.d").read_text().partition(":")[2].replace("\\\n", " ")
paths = sorted(set(shlex.split(text)))
(base / "dependency_hashes.json").write_text(json.dumps({"status": "COMPILE_INPUTS", "count": len(paths),
    "files": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}}, indent=1) + "\n")
print(f"dependencies hashed: {len(paths)}")
PY
cuobjdump --list-elf "$build_dir/operator_profiler" > "$build_dir/elf_list.txt" 2>&1 || true
readelf -d "$build_dir/operator_profiler" | grep -E 'NEEDED|RPATH|RUNPATH' > "$build_dir/dynamic_section.txt" 2>&1 || true
echo 'COMPILED_ONLY_NOT_GPU_VALIDATED'
