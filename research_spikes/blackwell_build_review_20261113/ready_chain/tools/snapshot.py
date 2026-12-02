#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Entry-snapshot identity of the private Blackwell Cholesky chain (v2). `write` lists every tool, script and generated plan
file of this directory in SNAPSHOT.sha256 (the delivered version). `verify` runs at chain entry and checks, each a STOP:
- every listed file has its hash, and tools/*.py, scripts/*.sh and plans/** hold no unlisted file;
- the CPU tree (BW_CPU_TREE or the surrounding research_spikes) equals each family's generation record: simulator sources,
  every cost file platforms.blackwell reads, the input and the platform fingerprint;
- the executor: full binary sha256, and for a real run the sm_120 build manifest (blackwell_build_20261113, JSON, bound by
  its full sha256): that binary, the private build root's source / SNAPSHOT_FILES.json / build script / compile command record,
  every actual included snapshot header and every toolkit/system header, all re-hashed where they are (build_problems).
  Without a manifest only a SYNTHETIC self-test may proceed, labelled as such.
It writes snapshot.json; calibrate / gen_controls / freeze / analyze re-run check() against it (the same version end to end,
including the build binding), and the runner's sha256 recorded there is what every environment.txt must carry.
  usage: snapshot.py write
         snapshot.py verify --binary PATH --binary-sha SHA256 [--build-manifest FILE --build-manifest-sha SHA256]
                            --out snapshot.json [--allow-synthetic]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign  # noqa: E402

MANIFEST = campaign.STUDY / "SNAPSHOT.sha256"
RUNNER = campaign.STUDY / "scripts" / "run_chol_blackwell.sh"
CHAIN = campaign.STUDY / "scripts" / "run_chain_blackwell.sh"


def listed_files():
    files = sorted(campaign.STUDY.glob("tools/*.py")) + sorted(campaign.STUDY.glob("scripts/*.sh"))
    files += sorted(f for f in (campaign.STUDY / "plans").rglob("*") if f.is_file())
    return [f.relative_to(campaign.STUDY).as_posix() for f in files]


def read_manifest():
    return {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in MANIFEST.read_text().splitlines() if "  " in line}


def source_problems():
    if not MANIFEST.exists():
        return ["SNAPSHOT.sha256 missing"]
    want = read_manifest()
    problems = [f"{f}: changed after the snapshot" for f, h in want.items() if not (campaign.STUDY / f).exists() or campaign.sha(campaign.STUDY / f) != h]
    problems += [f"{f}: not in the snapshot" for f in listed_files() if f not in want]
    return problems


def tree_problems(p=None):
    problems = []
    for fam in campaign.FAMILIES + (campaign.CALIBRATION_FAMILY,):
        rec_path = campaign.STUDY / "plans" / f"plans_{campaign.PLATFORM.lower()}_{fam}" / "generation_record.json"
        rec = json.loads(rec_path.read_text()) if rec_path.exists() else {}
        diff = campaign.tree_differences(rec, p)
        if diff:
            problems.append(f"CPU tree {campaign.SPIKES} differs from the {fam} generation record: {diff}")
    return problems


BUILD_KIND = "blackwell_cholesky_build_manifest"
BUILD_STATUS = "COMPILED_ONLY_NOT_GPU_VALIDATED"


def build_problems(manifest_path, manifest_sha, binary_sha):
    """The private sm_120 build binding (blackwell_build_20261113/tools/make_build_manifest.py): every identity it lists is
    re-hashed in place. Compile provenance only; it says nothing about GPU correctness."""
    path = Path(manifest_path)
    if not path.is_file() or len(manifest_sha or "") != 64 or campaign.sha(path) != manifest_sha:
        return [f"build manifest {path} is not the declared full sha256 {manifest_sha}"]
    doc = json.loads(path.read_text())
    problems = []
    if doc.get("kind") != BUILD_KIND or doc.get("status") != BUILD_STATUS or doc.get("schema_version") != 1:
        problems.append("build manifest kind/status/version is not a completed private compile")
    if doc.get("binary_sha256") != binary_sha:
        problems.append(f"build manifest binary_sha256 {doc.get('binary_sha256')!r} is not the executor {binary_sha}")
    if doc.get("architecture", {}).get("elf_sm_120") is not True:
        problems.append("build manifest does not record an sm_120 ELF")
    root = Path(doc.get("build_root", "/nonexistent"))
    bound = dict(doc.get("build_files", {}))
    bound.update({f"snapshot/{name}": digest for name, digest in doc.get("dependencies", {}).get("snapshot", {}).items()})
    if not bound or not doc.get("dependencies", {}).get("toolkit_and_system"):
        problems.append("build manifest binds no source / header dependency")
    for name, digest in bound.items():
        f = root / name
        if not f.is_file() or campaign.sha(f) != digest:
            problems.append(f"build input {f} missing or changed")
    for name, digest in doc.get("dependencies", {}).get("toolkit_and_system", {}).items():
        if not Path(name).is_file() or campaign.sha(name) != digest:
            problems.append(f"toolkit/system header {name} missing or changed")
    return problems


def check(snapshot_path, allow_synthetic=False):
    """Re-derive the snapshot now and compare it with snapshot.json (called by every later step)."""
    path = Path(snapshot_path)
    if not path.exists():
        return [f"no snapshot record {path}"]
    snap = json.loads(path.read_text())
    problems = source_problems() + tree_problems()
    if snap.get("manifest_sha256") != (campaign.sha(MANIFEST) if MANIFEST.exists() else None):
        problems.append("SNAPSHOT.sha256 differs from the one verified at chain entry")
    if snap.get("tree") != campaign.tree_identity():
        problems.append("CPU tree differs from the one verified at chain entry")
    if snap.get("synthetic") and not allow_synthetic:
        problems.append("SYNTHETIC snapshot (CPU self-test): refused")
    build = snap.get("build_manifest")
    if isinstance(build, dict):
        problems += build_problems(build["path"], build["sha256"], snap.get("binary_sha256"))
    elif not allow_synthetic:
        problems.append("snapshot carries no build binding")
    return problems


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("write")
    v = sub.add_parser("verify")
    v.add_argument("--binary", type=Path, required=True)
    v.add_argument("--binary-sha", required=True)
    v.add_argument("--build-manifest", type=Path, default=None)
    v.add_argument("--build-manifest-sha", default=None)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--allow-synthetic", action="store_true")
    a = ap.parse_args()
    if a.cmd == "write":
        MANIFEST.write_text("".join(f"{campaign.sha(campaign.STUDY / f)}  {f}\n" for f in listed_files()))
        print(f"{MANIFEST}: {len(listed_files())} files")
        return 0
    problems = source_problems() + tree_problems()
    if len(a.binary_sha) != 64 or not a.binary.exists() or campaign.sha(a.binary) != a.binary_sha:
        problems.append(f"binary {a.binary} is not the declared full sha256 {a.binary_sha}")
    build = None
    if a.build_manifest:
        problems += build_problems(a.build_manifest, a.build_manifest_sha, a.binary_sha)
        build = {"path": str(a.build_manifest.resolve()), "sha256": a.build_manifest_sha}
    elif not a.allow_synthetic:
        problems.append("no build manifest: the sm_120 private build (source + header dependencies) is not bound; only a SYNTHETIC self-test may proceed")
    if problems:
        print("\n".join(f"   {x}" for x in problems[:40]))
        print(f"STOP: snapshot refused -- {len(problems)} problems")
        return 5
    doc = {"status": "SYNTHETIC self-test snapshot" if a.allow_synthetic and build is None else "VERIFIED at chain entry",
           "synthetic": bool(a.allow_synthetic), "study": str(campaign.STUDY), "cpu_tree": str(campaign.SPIKES),
           "manifest_sha256": campaign.sha(MANIFEST), "files": read_manifest(), "tree": campaign.tree_identity(),
           "binary_sha256": a.binary_sha, "build_manifest": build or "NOT BOUND: sm_120 private build pending (SYNTHETIC only)",
           "runner_sha256": campaign.sha(RUNNER), "chain_sha256": campaign.sha(CHAIN)}
    campaign.dump(a.out, doc)
    print(f"snapshot {doc['status']}: {len(doc['files'])} files, tree {campaign.SPIKES}, binary {a.binary_sha[:16]} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
