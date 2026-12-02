#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Explicit private front-end compile only; never invoke the application/oarsub."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile


HERE = Path(__file__).resolve().parent
SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
       "-o", "ConnectTimeout=20", "-o", "ProxyJump=jchen@access.grid5000.fr", "jchen@lille.grid5000.fr"]
SCP = ["scp", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=20",
       "-o", "ProxyJump=jchen@access.grid5000.fr"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    preparation = json.loads((HERE / "executor" / "PREPARATION_MANIFEST.json").read_text())
    for name, expected in preparation["files"].items():
        if sha(HERE / "executor" / name) != expected:
            raise ValueError(f"source preparation manifest mismatch: {name}")
    files = [*preparation["files"], "PREPARATION_MANIFEST.json"]
    hashes = {name: sha(HERE / "executor" / name) for name in files}
    identity = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    remote = f"/home/jchen/g5k/dvfs_boundary_driver_20261112_codex_{identity[:12]}"
    if not args.execute:
        print(json.dumps({"status": "PREVIEW_ONLY", "remote": remote, "source_hashes": hashes}, indent=2))
        return 0
    output = HERE / f"frontend_build_{identity[:12]}"
    output.mkdir(exist_ok=False)
    archive = output / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as package:
        for name in files:
            package.add(HERE / "executor" / name, arcname=name, recursive=False)
    receipt = {"status": "STARTED", "remote": remote, "source_hashes": hashes,
               "archive_sha256": sha(archive), "scope": "front-end compile only; no application/GPU/job invocation"}

    def run(command, filename, payload=None):
        with (output / filename).open("wb") as log:
            result = subprocess.run(command, input=payload, stdout=log, stderr=subprocess.STDOUT, check=False)
        receipt[filename] = {"exit_code": result.returncode, "sha256": sha(output / filename)}
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return result.returncode

    init = b'set -euo pipefail\ncase "$1" in /home/jchen/g5k/dvfs_boundary_driver_20261112_codex_*) ;; *) exit 2;; esac\nmkdir -m 700 "$1"\n'
    if run(SSH + [shlex.join(["bash", "-s", "--", remote])], "init.log", init):
        raise SystemExit("private-directory creation failed; no overwrite or application run")
    if run(SCP + [str(archive), f"jchen@lille.grid5000.fr:{remote}/source.tar.gz"], "upload.log"):
        raise SystemExit("private source upload failed")
    script = r'''set -euo pipefail
cd "$1"
printf '%s  source.tar.gz\n' "$2" > source_archive.sha256
sha256sum -c source_archive.sha256
tar xzf source.tar.gz
source_headers=/home/jchen/g5k/matched_pool_executor_20261112/cccl_headers
test -d "$source_headers/cudax/include"
cp -a "$source_headers" cccl_headers
module load cuda-toolkit/12.9.1
set +e
bash build_sm80.sh "$PWD/cccl_headers" "$PWD/build-sm80"
result=$?
set -e
printf '%s\n' "$result" > compile_exit_code.txt
if test -f build-sm80/compile.log; then tail -70 build-sm80/compile.log; fi
if test -f build-sm80/dependency.log; then tail -10 build-sm80/dependency.log; fi
if test "$result" = 0; then
python3 - <<'PY'
from pathlib import Path
import hashlib,json,shlex
base=Path('build-sm80')
text=(base/'dependencies.d').read_text().partition(':')[2].replace('\\\n',' ')
paths=sorted(set(shlex.split(text)))
hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
(base/'actual_dependency_hashes.json').write_text(json.dumps({'status':'COMPILE_INPUTS_ONLY','files':hashes},indent=2)+'\n')
print('Recorded actual included dependencies:',len(hashes))
PY
fi
exit "$result"
'''
    # No shell interpolation of paths or source contents; remote arguments are shell-quoted.
    result = run(SSH + [shlex.join(["bash", "-l", "-s", "--", remote, sha(archive)])],
                 "compile_remote.log", script.encode())
    fetch = output / "returned"
    fetch.mkdir()
    run(SCP + ["-r", f"jchen@lille.grid5000.fr:{remote}/build-sm80", str(fetch)], "fetch.log")
    receipt["status"] = "COMPILED_ONLY_NOT_GPU_VALIDATED" if result == 0 else "COMPILE_FAILED_NO_GPU_INVOCATION"
    receipt["source_unchanged_after_compile"] = all(sha(HERE / "executor" / name) == hashes[name] for name in files)
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": receipt["status"], "receipt": str(output / "receipt.json")}, indent=2))
    return result


if __name__ == "__main__":
    raise SystemExit(main())
