#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Deploy the private Blackwell chain + CPU tree to a NEW Nancy front-end directory and run front-end CPU checks only.

Writes deploy/run_granite_production.oar (never submitted) with the actual remote paths and full SHAs, lists every
deployed file in deploy/DEPLOY_FILES.json, and with --execute: creates the private directory (refused if it exists),
uploads, re-hashes there (check_deploy.py), makes the deployment and the build root readable for the root-run runner
(a+rX, no content change), and runs: bash -n on the scripts, Python syntax of every tool / simulator module, each tool's
--help, budget.py, and snapshot.py verify against the real binary (hashed, never executed), the BUILD_MANIFEST and the
deployed CPU tree. No GPU query, application run, oarsub or queue change.
  usage: deploy_chain.py [--execute]
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

HERE = Path(__file__).resolve().parents[1]
DEPLOY = HERE / "deploy"
HOST = "jchen@nancy.grid5000.fr"
OPTIONS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=20", "-o", "ProxyJump=jchen@access.grid5000.fr"]
SSH = ["ssh", "-T", *OPTIONS, HOST]
SCP = ["scp", *OPTIONS]
WALLTIME = "7:00:00"  # ~2.3x the 3.06 h upper predicted replay time of chain/plans/budget.txt; not a runtime prediction

OAR = """#!/bin/bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Blackwell Cholesky production chain on one Nancy granite node (2x RTX PRO 6000 Blackwell Server Edition).
# Prepared by blackwell_build_20261113; NOT SUBMITTED. Protocol blackwell_cholesky_20261110_review/PROTOCOL.md unchanged:
# HEFT k2 f_max reference, staged transport, tile 4096 x 16, the ten-point grid, M=0, five blocks, same-cut controls.
# Every gate (node record, actual memory.total admission, reference/staged verification, calibration, materialization,
# copy-source, freeze, five blocks, analysis) runs inside run_chain_blackwell.sh in this allocation; none is assumed passed.
#OAR -n bw-chol-chain
#OAR -q production
#OAR -p cluster='granite'
#OAR -l host=1,walltime={walltime}
#OAR -O {remote}/results/OAR_%jobid%.out
#OAR -E {remote}/results/OAR_%jobid%.err
set -euo pipefail
deploy={remote}
[[ -n ${{OAR_JOB_ID:-}} ]] || {{ echo "not inside an OAR allocation" >&2; exit 2; }}
echo "host=$(hostname) job=${{OAR_JOB_ID}} start=$(date -u +%FT%TZ)"
sudo-g5k id >/dev/null 2>&1 || {{ echo "sudo-g5k unavailable" >&2; exit 5; }}
module load {module}
python3 -I -B "${{deploy}}/check_deploy.py" "${{deploy}}"
export PLANNED_CHOLESKY_BINARY={binary}
export BINARY_SHA={binary_sha}
export BUILD_MANIFEST="${{deploy}}/BUILD_MANIFEST.json"
export BUILD_MANIFEST_SHA={manifest_sha}
export BW_CPU_TREE="${{deploy}}/cpu_tree"
export PYTHONDONTWRITEBYTECODE=1
bash "${{deploy}}/chain/scripts/run_chain_blackwell.sh" "${{deploy}}/results/chain_${{OAR_JOB_ID}}"
"""

CHECKS = r'''set -euo pipefail
cd "$1"
printf '%s  deploy.tar.gz\n' "$2" > deploy_archive.sha256
sha256sum -c deploy_archive.sha256
tar xzf deploy.tar.gz
mkdir results frontend_check
python3 -I -B check_deploy.py "$PWD"
chmod -R a+rX "$PWD" "$3"
chmod 0755 run_granite_production.oar
module load "$4"
bash -n chain/scripts/run_chain_blackwell.sh chain/scripts/run_chol_blackwell.sh && bash -n run_granite_production.oar && echo "bash -n: OK"
python3 -I -B -c 'import ast, sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]; print("python syntax:", len(sys.argv) - 1, "files OK")' \
  chain/tools/*.py cpu_tree/region_scheduler_sim/*.py check_deploy.py
export BW_CPU_TREE="$PWD/cpu_tree"
for tool in chain/tools/*.py; do
  case "$(basename "$tool")" in campaign.py) continue;; esac
  python3 -I -B "$tool" --help > /dev/null 2> "frontend_check/help_$(basename "$tool").err" || { echo "--help failed: $tool"; cat "frontend_check/help_$(basename "$tool").err"; exit 6; }
done
echo "tool --help: OK"
python3 -I -B chain/tools/budget.py --plans chain/plans > frontend_check/budget.txt
python3 -I -B chain/tools/snapshot.py verify --binary "$5" --binary-sha "$6" --build-manifest BUILD_MANIFEST.json \
  --build-manifest-sha "$7" --out frontend_check/snapshot.json | tee frontend_check/snapshot_verify.log
python3 --version > frontend_check/python_version.txt
find . -name __pycache__ | grep . && { echo "unexpected bytecode"; exit 7; } || true
echo FRONTEND_CPU_CHECKS_PASS
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((HERE / "build/BUILD_MANIFEST.json").read_text())
    manifest_sha = sha(HERE / "build/BUILD_MANIFEST.json")
    sources = {f"chain/{p.relative_to(HERE / 'chain')}": p for p in sorted((HERE / "chain").rglob("*")) if p.is_file()}
    sources.update({f"cpu_tree/{p.relative_to(HERE / 'cpu_tree')}": p for p in sorted((HERE / "cpu_tree").rglob("*")) if p.is_file()})
    sources["BUILD_MANIFEST.json"] = HERE / "build/BUILD_MANIFEST.json"
    sources["check_deploy.py"] = DEPLOY / "check_deploy.py"
    if any("__pycache__" in name for name in sources):
        raise SystemExit("bytecode in the deployment sources")
    identity = hashlib.sha256(json.dumps({n: sha(p) for n, p in sources.items()}, sort_keys=True).encode()).hexdigest()
    remote = f"/home/jchen/g5k/blackwell_chain_20261113_{identity[:12]}"
    oar = DEPLOY / "run_granite_production.oar"
    text = OAR.format(walltime=WALLTIME, remote=remote, module=manifest["module"], binary=manifest["binary_path"],
                      binary_sha=manifest["binary_sha256"], manifest_sha=manifest_sha)
    if oar.exists() and oar.read_text() != text:
        raise SystemExit(f"{oar} exists with other content")
    oar.write_text(text)
    oar.chmod(0o755)
    sources["run_granite_production.oar"] = oar
    files = {name: sha(path) for name, path in sources.items()}
    (DEPLOY / "DEPLOY_FILES.json").write_text(json.dumps({"schema_version": 1, "remote": remote, "content_identity_sha256": identity,
                                                          "files": files}, indent=1, sort_keys=True) + "\n")
    summary = {"remote": remote, "files": len(files), "build_root": manifest["build_root"], "binary_sha256": manifest["binary_sha256"],
               "build_manifest_sha256": manifest_sha, "oar": str(oar), "submitted": False}
    if not args.execute:
        print(json.dumps(dict(summary, status="PREVIEW_ONLY"), indent=1))
        return 0
    output = DEPLOY / "frontend_check"
    output.mkdir(exist_ok=False)
    archive = output / "deploy.tar.gz"
    with tarfile.open(archive, "w:gz") as package:
        package.add(DEPLOY / "DEPLOY_FILES.json", arcname="DEPLOY_FILES.json")
        for name, path in sources.items():
            package.add(path, arcname=name, recursive=False)
    receipt = dict(summary, status="STARTED", archive_sha256=sha(archive), scope="upload + front-end CPU checks; no GPU/application/oarsub")

    def run(command, name, payload=None):
        with (output / name).open("wb") as log:
            result = subprocess.run(command, input=payload, stdout=log, stderr=subprocess.STDOUT, check=False)
        receipt[name] = {"exit_code": result.returncode, "sha256": sha(output / name)}
        (output / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
        return result.returncode

    init = b'set -euo pipefail\ncase "$1" in /home/jchen/g5k/blackwell_chain_20261113_*) ;; *) exit 2;; esac\nmkdir -m 700 "$1"\n'
    if run(SSH + [shlex.join(["bash", "-s", "--", remote])], "init.log", init):
        raise SystemExit("private directory creation refused (exists?); nothing overwritten")
    if run(SCP + [str(archive), f"{HOST}:{remote}/deploy.tar.gz"], "upload.log"):
        raise SystemExit("upload failed")
    result = run(SSH + [shlex.join(["bash", "-l", "-s", "--", remote, sha(archive), manifest["build_root"], manifest["module"],
                                    manifest["binary_path"], manifest["binary_sha256"], manifest_sha])], "frontend_checks.log", CHECKS.encode())
    run(SCP + ["-r", f"{HOST}:{remote}/frontend_check", str(output / "returned")], "fetch.log")
    receipt["status"] = "FRONTEND_CPU_CHECKS_PASS" if result == 0 else "FRONTEND_CPU_CHECKS_FAILED"
    (output / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({"status": receipt["status"], "remote": remote}, indent=1))
    return result


if __name__ == "__main__":
    raise SystemExit(main())
