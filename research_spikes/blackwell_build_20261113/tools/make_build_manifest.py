#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""BUILD_MANIFEST.json from the returned front-end build evidence (never from a binary sha alone).

Re-hashes every returned file and requires it to agree with what the front end recorded: binary, source, build script,
compile command record, nvcc version, dry-run (real host compiler), the actual -M dependency list split into snapshot
headers (each equal to SNAPSHOT_FILES.json) and toolkit/system headers, the sm_120 ELF / PTX lists, NEEDED / RUNPATH and
ldd. The chain's snapshot.py re-hashes the listed build-root files and headers in place on the node.
  usage: make_build_manifest.py --build build/ --out build/BUILD_MANIFEST.json
"""
import argparse
import hashlib
import json
import shlex
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RECORDS = ("build_config.txt", "nvcc_version.txt", "dryrun.log", "dependencies.d", "compile.log", "dependency.log",
           "hashes.txt", "build_evidence.json", "cuobjdump_elf.txt", "cuobjdump_ptx.txt", "readelf_dynamic.txt", "ldd.txt",
           "compile_exit_code.txt")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    receipt = json.loads((args.build / "receipt.json").read_text())
    returned = args.build / "returned" / "build-sm120"
    evidence = json.loads((returned / "build_evidence.json").read_text())
    snapshot = json.loads((HERE / "SNAPSHOT_FILES.json").read_text())
    problems = []
    if receipt.get("status") != "COMPILED_ONLY_NOT_GPU_VALIDATED" or evidence.get("status") != "COMPILED_ONLY_NOT_GPU_VALIDATED":
        problems.append("the front-end compile did not complete")
    if (returned / "compile_exit_code.txt").read_text().strip() != "0":
        problems.append("compile exit code is not 0")
    if sha(returned / "planned_cholesky") != evidence["binary_sha256"]:
        problems.append("returned binary differs from the front-end record")
    if receipt.get("snapshot_identity_sha256") != snapshot["identity_sha256"] or not receipt.get("snapshot_unchanged_after_compile"):
        problems.append("snapshot identity differs or changed after the compile")
    if evidence["source_sha256"] != snapshot["files"]["src/planned_cholesky.cu"] or evidence["build_script_sha256"] != snapshot["files"]["build_sm120.sh"]:
        problems.append("source / build script differ from the snapshot")
    if any(snapshot["files"].get(k) != v for k, v in evidence["snapshot_dependencies"].items()):
        problems.append("an included snapshot header differs from SNAPSHOT_FILES.json")
    deps = shlex.split((returned / "dependencies.d").read_text().partition(":")[2].replace("\\\n", " "))
    if len(set(deps)) != evidence["dependency_count"] or evidence["dependency_count"] != len(evidence["snapshot_dependencies"]) + len(evidence["toolkit_and_system_dependencies"]):
        problems.append("dependency count differs from dependencies.d")
    hashes = dict(reversed(line.split(None, 1)) for line in (returned / "hashes.txt").read_text().splitlines())
    if sorted(hashes.values()) != sorted([evidence["source_sha256"], evidence["binary_sha256"]]):
        problems.append("hashes.txt differs from the evidence")
    if not evidence["elf_sm_120"] or evidence["ldd_not_found"] and any("nvidia-ml" not in l and "libcuda.so" not in l for l in evidence["ldd_not_found"]):
        problems.append("no sm_120 ELF, or an unresolved library other than the driver's libcuda / libnvidia-ml")
    # The front-end collector resolved gcc/g++ with the outer PATH; nvcc runs them with its dry-run PATH. The supplemental
    # read-only query host_compiler_resolution.json (same build root) is the authoritative host-compiler record.
    resolution = json.loads((args.build / "returned" / "host_compiler_resolution.json").read_text())
    if resolution.get("dryrun_sha256") != sha(returned / "dryrun.log") or not resolution.get("compilers"):
        problems.append("host compiler resolution is not bound to this dry run")
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems))
    config = dict(line.split("=", 1) for line in (returned / "build_config.txt").read_text().splitlines() if "=" in line)
    root = receipt["remote"]
    build_files = {f"build-sm120/{name}": sha(returned / name) for name in RECORDS}
    build_files["build-sm120/planned_cholesky"] = evidence["binary_sha256"]
    build_files["SNAPSHOT_FILES.json"] = sha(HERE / "SNAPSHOT_FILES.json")
    build_files["host_compiler_resolution.json"] = sha(args.build / "returned" / "host_compiler_resolution.json")
    build_files["snapshot/src/planned_cholesky.cu"] = evidence["source_sha256"]
    build_files["snapshot/build_sm120.sh"] = evidence["build_script_sha256"]
    manifest = {
        "schema_version": 1, "kind": "blackwell_cholesky_build_manifest", "status": "COMPILED_ONLY_NOT_GPU_VALIDATED",
        "gpu_validated": False, "binary_sha256": evidence["binary_sha256"], "binary_path": f"{root}/build-sm120/planned_cholesky",
        "build_root": root, "host": receipt["host"], "module": receipt["module"],
        "snapshot_identity_sha256": snapshot["identity_sha256"], "snapshot_archive_sha256": receipt["archive_sha256"],
        "source": {"path": "snapshot/src/planned_cholesky.cu", "sha256": evidence["source_sha256"]},
        "compile": {"nvcc": config["compiler"], "nvcc_version": (returned / "nvcc_version.txt").read_text().strip().splitlines()[-2:],
                    "cuda_root": config["cuda_root"], "compile_flags": config["compile_flags"].strip(),
                    "link_flags": config["link_flags"].strip(), "host_compilers": resolution["compilers"],
                    "host_compilers_superseded_record": {"value": evidence["host_compilers"], "reason": resolution["superseded"]},
                    "script": "snapshot/build_sm120.sh"},
        "architecture": {"elf_sm_120": evidence["elf_sm_120"], "elf": evidence["elf_list"], "ptx": evidence["ptx_list"]},
        "dynamic": {"needed": evidence["needed"], "runpath": evidence["runpath"], "ldd_unresolved_without_ld_library_path": evidence["ldd_not_found"]},
        "dependency_count": evidence["dependency_count"],
        "dependencies": {"snapshot": evidence["snapshot_dependencies"], "toolkit_and_system": evidence["toolkit_and_system_dependencies"]},
        "build_files": build_files,
        "local_receipt": {"path": str((args.build / "receipt.json").resolve().relative_to(HERE)), "sha256": sha(args.build / "receipt.json")},
        "scope": "compile provenance only; staged correctness, capacity, copy-source, calibration and timing are node gates",
    }
    args.out.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"manifest": str(args.out), "sha256": sha(args.out), "binary_sha256": manifest["binary_sha256"],
                      "dependencies": manifest["dependency_count"]}, indent=1))


if __name__ == "__main__":
    main()
