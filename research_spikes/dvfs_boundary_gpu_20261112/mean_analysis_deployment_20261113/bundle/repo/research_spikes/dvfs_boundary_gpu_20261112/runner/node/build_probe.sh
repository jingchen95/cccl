#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
set -euo pipefail

# Compile only. Never execute the helper, query a GPU, or submit a job.
[[ $# == 1 ]] || { echo 'usage: build_probe.sh NEW_BUILD_DIR' >&2; exit 2; }
probe_build_dir=$1
[[ ! -e "$probe_build_dir" ]] || { echo 'refusing an existing build directory' >&2; exit 2; }
source_dir=$(cd "$(dirname "$0")" && pwd)
compiler=${CXX:-c++}
cuda_root=${CUDA_ROOT:-$(dirname "$(dirname "$(command -v nvcc)")")}
mkdir -p "$probe_build_dir"
flags=(-std=c++17 -O2 -I"$cuda_root/include")
"$compiler" --version > "$probe_build_dir/compiler.txt"
printf '%q ' "$compiler" "${flags[@]}" > "$probe_build_dir/command.txt"
printf '\n' >> "$probe_build_dir/command.txt"
"$compiler" "${flags[@]}" -M "$source_dir/inspect_node.cpp" -o "$probe_build_dir/dependencies.d"
"$compiler" "${flags[@]}" "$source_dir/inspect_node.cpp" \
  -L"$cuda_root/lib64" -L"$cuda_root/lib64/stubs" -Wl,-rpath,"$cuda_root/lib64" \
  -lcudart -lnvidia-ml -o "$probe_build_dir/inspect_node" > "$probe_build_dir/compile.log" 2>&1
python3 - "$source_dir" "$probe_build_dir" <<'PY'
from pathlib import Path
import hashlib,json,shlex,shutil,sys
source,build=map(lambda p:Path(p).resolve(),sys.argv[1:])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
dependencies=shlex.split((build/'dependencies.d').read_text().partition(':')[2].replace('\\\n',' '))
manifest={'files':{p:sha(Path(p)) for p in sorted(set(dependencies))}}
(build/'actual_dependencies.json').write_text(json.dumps(manifest,indent=2)+'\n')
includes=build/'include_snapshot';includes.mkdir()
mapping={}
for path,digest in manifest['files'].items():
 target=includes/digest
 if not target.exists(): shutil.copy2(path,target)
 if sha(target)!=digest: raise RuntimeError('include snapshot mismatch')
 mapping[path]=str(target.relative_to(build))
shutil.copy2(source/'inspect_node.cpp',build/'inspect_node.cpp')
binding={'kind':'boundary_node_probe_build','status':'COMPILED_ONLY',
 'binary':{'path':'inspect_node','sha256':sha(build/'inspect_node')},
 'source':{'path':'inspect_node.cpp','sha256':sha(build/'inspect_node.cpp')},
 'dependency_manifest':{'path':'actual_dependencies.json','sha256':sha(build/'actual_dependencies.json')},
 'dependency_paths':mapping,'gpu_query_performed':False,'gpu_kernels_executed':False}
(build/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
print(json.dumps({'status':'COMPILED_ONLY','dependencies':len(mapping),'binary_sha256':binding['binary']['sha256']}))
PY
