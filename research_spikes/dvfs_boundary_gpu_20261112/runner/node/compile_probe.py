#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Private front-end compile of the query helper; never execute the helper."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    identity = hashlib.sha256((HERE / "inspect_node.cpp").read_bytes() + (HERE / "build_probe.sh").read_bytes()).hexdigest()[:12]
    output = HERE / f"frontend_build_{identity}"
    remote = f"/home/jchen/g5k/boundary_node_probe_20261112_{identity}"
    if not args.execute:
        print(json.dumps({"status": "PREVIEW_ONLY", "remote": remote, "gpu_queries": False}))
        return 0
    output.mkdir(exist_ok=True)
    if (output / "init.log").exists():
        raise FileExistsError("a compile attempt already exists; preserve it")
    spec = importlib.util.spec_from_file_location("boundary_compile_frontend", ROOT / "compile_frontend.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    receipt = {"status": "STARTED", "remote": remote, "source_sha256": sha(HERE / "inspect_node.cpp"),
               "build_script_sha256": sha(HERE / "build_probe.sh"), "gpu_queries": False, "gpu_kernels": False}

    def run(command, log_name, payload=None):
        with (output / log_name).open("wb") as log:
            completed = subprocess.run(command, input=payload, stdout=log, stderr=subprocess.STDOUT, check=False)
        receipt[log_name] = {"exit_code": completed.returncode, "sha256": sha(output / log_name)}
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return completed.returncode

    if run(helper.SSH + [shlex.join(["bash", "-s", "--", remote])], "init.log", b'set -euo pipefail\nmkdir -m 700 "$1"\n'):
        raise SystemExit("private directory creation failed; no overwrite")
    if run(helper.SCP + [str(HERE / "inspect_node.cpp"), str(HERE / "build_probe.sh"),
                         f"jchen@lille.grid5000.fr:{remote}/"], "upload.log"):
        raise SystemExit("source upload failed")
    script = b'''set -euo pipefail
cd "$1"
module load cuda-toolkit/12.9.1
set +e
bash build_probe.sh "$PWD/build"
result=$?
set -e
if test -f build/compile.log; then tail -35 build/compile.log; fi
exit "$result"
'''
    result = run(helper.SSH + [shlex.join(["bash", "-l", "-s", "--", remote])], "compile.log", script)
    returned = output / "returned"
    returned.mkdir(exist_ok=False)
    fetched = run(helper.SCP + ["-r", f"jchen@lille.grid5000.fr:{remote}/build", str(returned)], "fetch.log")
    receipt["status"] = "COMPILED_ONLY_NOT_QUERIED" if result == 0 and fetched == 0 else "COMPILE_OR_FETCH_FAILED"
    receipt["source_unchanged"] = sha(HERE / "inspect_node.cpp") == receipt["source_sha256"]
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": receipt["status"], "receipt": str(output / "receipt.json")}))
    return result or fetched


if __name__ == "__main__":
    raise SystemExit(main())
