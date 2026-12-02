#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Content-bound private source snapshot of planned_cholesky for the Blackwell sm_120 build.

Copies the local working-tree bytes (uncommitted changes included) of planned_cholesky.cu, the region-planner test
header directory and the CCCL header trees into a NEW directory, and records every file's sha256, the git HEAD blob
of each modified file and its working-tree diff. Shared sources are only read. A clean git tree is not required: the
identity is the actual bytes listed in SNAPSHOT_FILES.json.
  usage: make_snapshot.py --out NEW_DIR
"""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SPIKES = REPO / "research_spikes"
# snapshot path -> origin (files or directories)
LAYOUT = {
    "src/planned_cholesky.cu": SPIKES / "cholesky_phase3b/src/planned_cholesky.cu",
    "local_include": SPIKES / "cudastf_region_planner/test",
    "cccl/cudax/include": REPO / "cudax/include",
    "cccl/libcudacxx/include": REPO / "libcudacxx/include",
    "cccl/cub/cub": REPO / "cub/cub",
    "cccl/thrust/thrust": REPO / "thrust/thrust",
}
# only headers are taken from the region-planner test directory (its .cu programs are other executables)
HEADER_SUFFIXES = (".cuh", ".h", ".hpp")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, check=True).stdout


def copy_tree(origin, target):
    copied = []
    for path in sorted(p for p in origin.rglob("*") if p.is_file()):
        if origin.name == "test" and path.suffix not in HEADER_SUFFIXES:
            continue
        if "__pycache__" in path.parts or path.name == ".DS_Store":
            continue
        destination = target / path.relative_to(origin)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        copied.append((destination, path))
    return copied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    pairs = []
    for name, origin in LAYOUT.items():
        target = out / name
        if origin.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, target)
            pairs.append((target, origin))
        else:
            pairs += copy_tree(origin, target)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "build_sm120.sh", out / "build_sm120.sh")
    pairs.append((out / "build_sm120.sh", Path(__file__).resolve().parents[1] / "build_sm120.sh"))
    files = {str(t.relative_to(out)): sha(t) for t, _ in pairs}
    for target, origin in pairs:
        if sha(origin) != files[str(target.relative_to(out))]:
            raise SystemExit(f"origin changed while copying: {origin}")
    head = git("rev-parse", "HEAD").decode().strip()
    status = git("status", "--porcelain", "--", *(str(o.relative_to(REPO)) for o in LAYOUT.values())).decode().splitlines()
    modified = {}
    diffs = out.parent / "provenance" / "diffs"
    for line in status:
        code, path = line[:2], line[3:]
        record = {"git_status": code.strip()}
        if code.strip() == "M":
            record["head_blob_sha256"] = hashlib.sha256(git("show", f"HEAD:{path}")).hexdigest()
            record["working_sha256"] = sha(REPO / path)
            diffs.mkdir(parents=True, exist_ok=True)
            diff = diffs / (path.replace("/", "__") + ".diff")
            diff.write_bytes(git("diff", "HEAD", "--", path))
            record["diff"] = {"path": str(diff.relative_to(out.parent)), "sha256": sha(diff)}
        modified[path] = record
    manifest = {"schema_version": 1, "kind": "blackwell_cholesky_source_snapshot",
                "identity_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
                "file_count": len(files), "files": files}
    (out.parent / "SNAPSHOT_FILES.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    provenance = {"repository": str(REPO), "git_head": head, "clean_tree_required": False,
                  "layout": {name: str(origin) for name, origin in LAYOUT.items()},
                  "working_tree_differences_in_snapshot_origins": modified,
                  "snapshot_identity_sha256": manifest["identity_sha256"],
                  "note": "identity is the copied bytes; git HEAD and diffs are provenance only"}
    (out.parent / "provenance").mkdir(exist_ok=True)
    (out.parent / "provenance" / "SOURCE_PROVENANCE.json").write_text(json.dumps(provenance, indent=1) + "\n")
    print(json.dumps({"snapshot": str(out), "files": len(files), "identity_sha256": manifest["identity_sha256"],
                      "modified_origins": sorted(p for p, r in modified.items() if r["git_status"] == "M")}, indent=1))


if __name__ == "__main__":
    main()
