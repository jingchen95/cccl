#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Bundle exact compile dependencies, without invoking a GPU application.

The original compiler manifest and receipt are retained. Explicit content
paths make the runtime identity check portable to an allocated compute node.
Default preview; --execute reads only the already built private frontend tree.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    base = args.build.resolve()
    receipt = base / "receipt.json"
    document = json.loads(receipt.read_text())
    source = ROOT / "executor/phase_boundary.cu"
    if (document.get("status") != "COMPILED_ONLY_NOT_GPU_VALIDATED"
            or document.get("source_unchanged_after_compile") is not True
            or document.get("source_hashes", {}).get(source.name) != sha(source)):
        raise ValueError("complete compile receipt for current source required")
    remote = document.get("remote", "")
    if re.fullmatch(r"/home/jchen/g5k/dvfs_boundary_driver_20261112_codex_[0-9a-f]{12}", remote) is None:
        raise ValueError("unexpected private compile directory")
    build = base / "returned/build-sm80"
    dependencies = build / "actual_dependency_hashes.json"
    files = json.loads(dependencies.read_text())["files"]
    binary = build / "phase_boundary"
    if not files or sha(source) not in files.values() or not binary.is_file():
        raise ValueError("missing actual compile artifacts")
    if not args.execute:
        print(json.dumps({"status": "PREVIEW_ONLY", "remote": remote, "dependencies": len(files),
                          "gpu_execution": False, "job_submission": False}, indent=2))
        return 0
    output = base / "runtime_bundle"
    output.mkdir(exist_ok=False)
    archive = output / "dependencies.tar"
    error = output / "dependency_fetch.stderr.txt"
    compiler = load_module("boundary_compile_settings", ROOT / "compile_frontend.py")
    payload = r'''import hashlib,io,json,sys,tarfile
from pathlib import Path
base=Path(sys.argv[1])/'build-sm80'
manifest=base/'actual_dependency_hashes.json'
if hashlib.sha256(manifest.read_bytes()).hexdigest()!=sys.argv[2]:
    raise ValueError('compiler manifest differs from returned original')
records=json.loads(manifest.read_text())['files']
checked={}
for name,digest in records.items():
    raw=Path(name).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('compile input changed: '+name)
    checked[digest]=raw
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as package:
    for digest,raw in sorted(checked.items()):
        item=tarfile.TarInfo(digest);item.size=len(raw);item.mode=0o600
        package.addfile(item,io.BytesIO(raw))
'''
    command = compiler.SSH + [shlex.join(["python3", "-", remote, sha(dependencies)])]
    with archive.open("xb") as stream, error.open("xb") as log:
        result = subprocess.run(command, input=payload.encode(), stdout=stream, stderr=log, check=False)
    if result.returncode:
        raise ValueError(f"dependency fetch failed ({result.returncode}); evidence retained")
    snapshot = output / "include_snapshot"
    snapshot.mkdir()
    expected = set(files.values())
    seen = set()
    with tarfile.open(archive) as package:
        for member in package:
            if not member.isfile() or member.name not in expected or member.name in seen:
                raise ValueError("unrecognised or duplicate dependency archive entry")
            raw = package.extractfile(member).read()
            if hashlib.sha256(raw).hexdigest() != member.name:
                raise ValueError("dependency archive content mismatch")
            (snapshot / member.name).write_bytes(raw)
            seen.add(member.name)
    if seen != expected:
        raise ValueError("dependency archive incomplete")
    approved = {"schema_version": 1, "kind": "boundary_approved_runtime",
                "status": "APPROVED_COMPILE_IDENTITY_NOT_GPU_VALIDATED",
                "source_sha256": sha(source), "binary_sha256": sha(binary),
                "frontend_receipt_sha256": sha(receipt),
                "dependency_manifest_sha256": sha(dependencies), "dependency_count": len(files)}
    approved_path = output / "approved_runtime.json"
    approved_path.write_text(json.dumps(approved, indent=2) + "\n")
    runner = load_module("boundary_process_binding", HERE / "process/run_contract.py")
    mapping = {name: str(snapshot / digest) for name, digest in files.items()}
    binding = runner.frontend_binding(receipt, dependencies, binary, source, path_map=mapping,
                                      approved_runtime=approved_path)
    binding_path = output / "runtime_binding.json"
    runner.dump(binding_path, binding)
    runner.check_binding(runner.reference(binding_path), output, False)
    result = {"status": "COMPILE_IDENTITY_AND_DEPENDENCIES_VERIFIED_NOT_GPU_VALIDATED",
              "runtime_binding": runner.reference(binding_path), "approved_runtime": runner.reference(approved_path),
              "dependencies": len(files), "unique_contents": len(seen), "fetch_exit_code": 0,
              "archive_sha256": sha(archive), "gpu_execution": False, "job_submission": False}
    runner.dump(output / "receipt.json", result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
