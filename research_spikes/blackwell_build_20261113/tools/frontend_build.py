#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Private Nancy front-end sm_120 compile of the content-bound snapshot; never runs the binary, never calls oarsub.

Default preview. --execute: create a NEW private directory on the Nancy front end (refused if it exists), upload the
snapshot archive, re-check every file against SNAPSHOT_FILES.json there, compile with build_sm120.sh under
`module load cuda-toolkit/12.9.1` (the module of earlier Nancy builds), hash every actual included dependency,
record nvcc / the real host compiler (from nvcc --dryrun) / ELF and PTX lists / NEEDED / RUNPATH / ldd, and fetch
the build directory. The returned evidence becomes the BUILD_MANIFEST (make_build_manifest.py).
  usage: frontend_build.py [--execute]
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

HERE = Path(__file__).resolve().parents[1]
HOST = "jchen@nancy.grid5000.fr"
OPTIONS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=20", "-o", "ProxyJump=jchen@access.grid5000.fr"]
SSH = ["ssh", "-T", *OPTIONS, HOST]
SCP = ["scp", *OPTIONS]
MODULE = "cuda-toolkit/12.9.1"

REMOTE = r'''set -euo pipefail
cd "$1"
printf '%s  snapshot.tar.gz\n' "$2" > snapshot_archive.sha256
sha256sum -c snapshot_archive.sha256
tar xzf snapshot.tar.gz
python3 -I - <<'PY'
import hashlib, json
from pathlib import Path
manifest = json.loads(Path('SNAPSHOT_FILES.json').read_text())
root = Path('snapshot')
actual = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
assert actual == manifest['files'], 'extracted snapshot differs from SNAPSHOT_FILES.json'
assert hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest() == manifest['identity_sha256']
print('snapshot files verified on the front end:', len(actual))
PY
module load "$3"
set +e
bash snapshot/build_sm120.sh "$PWD/build-sm120"
result=$?
set -e
printf '%s\n' "$result" > build-sm120/compile_exit_code.txt
tail -60 build-sm120/compile.log 2>/dev/null || true
tail -10 build-sm120/dependency.log 2>/dev/null || true
if test "$result" = 0; then
  b=build-sm120/planned_cholesky
  cuobjdump --list-elf "$b" > build-sm120/cuobjdump_elf.txt 2>&1 || true
  cuobjdump --list-ptx "$b" > build-sm120/cuobjdump_ptx.txt 2>&1 || true
  readelf -d "$b" > build-sm120/readelf_dynamic.txt 2>&1 || true
  env -u LD_LIBRARY_PATH ldd "$b" > build-sm120/ldd.txt 2>&1 || true
  python3 -I - "$PWD" <<'PY'
import hashlib, json, re, shlex, subprocess, sys
from pathlib import Path
top = Path(sys.argv[1]); build = top / 'build-sm120'; root = top / 'snapshot'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
text = (build / 'dependencies.d').read_text().partition(':')[2].replace('\\\n', ' ')
deps = sorted(set(shlex.split(text)))
inside, outside = {}, {}
for d in deps:
    p = Path(d).resolve()
    (inside if root in p.parents else outside)[str(p.relative_to(root)) if root in p.parents else str(p)] = sha(p)
manifest = json.loads((top / 'SNAPSHOT_FILES.json').read_text())['files']
assert all(manifest.get(k) == v for k, v in inside.items()), 'a snapshot dependency differs from SNAPSHOT_FILES.json'
dry = (build / 'dryrun.log').read_text()
hosts = sorted({tok for line in dry.splitlines() for tok in shlex.split(line.split('#$ ', 1)[-1])[:1]
                if re.search(r'(^|/)(gcc|g\+\+|c\+\+|cc)(-[0-9.]+)?$', tok)})
host = []
for h in hosts:
    path = subprocess.run(['bash', '-c', 'command -v "$0"', h], capture_output=True, text=True).stdout.strip() or h
    real = str(Path(path).resolve()) if path else h
    version = subprocess.run([real, '--version'], capture_output=True, text=True).stdout.splitlines()[:1]
    host.append({'invoked': h, 'resolved': real, 'sha256': sha(real), 'version': version})
elf = (build / 'cuobjdump_elf.txt').read_text()
needed = re.findall(r'\(NEEDED\)\s+Shared library: \[(.+?)\]', (build / 'readelf_dynamic.txt').read_text())
runpath = re.findall(r'\((?:RUNPATH|RPATH)\)\s+Library (?:runpath|rpath): \[(.+?)\]', (build / 'readelf_dynamic.txt').read_text())
evidence = {'status': 'COMPILED_ONLY_NOT_GPU_VALIDATED', 'binary_sha256': sha(build / 'planned_cholesky'),
            'source_sha256': sha(root / 'src/planned_cholesky.cu'), 'build_script_sha256': sha(root / 'build_sm120.sh'),
            'dependency_count': len(deps), 'snapshot_dependencies': inside, 'toolkit_and_system_dependencies': outside,
            'host_compilers': host, 'elf_sm_120': 'sm_120' in elf, 'elf_list': elf.splitlines(),
            'ptx_list': (build / 'cuobjdump_ptx.txt').read_text().splitlines(), 'needed': needed, 'runpath': runpath,
            'ldd_not_found': [l.strip() for l in (build / 'ldd.txt').read_text().splitlines() if 'not found' in l]}
(build / 'build_evidence.json').write_text(json.dumps(evidence, indent=1, sort_keys=True) + '\n')
print('dependencies:', len(deps), 'snapshot:', len(inside), 'toolkit/system:', len(outside), 'sm_120 ELF:', evidence['elf_sm_120'])
print('host compilers:', [(h['resolved'], h['version']) for h in host])
print('needed:', needed, 'runpath:', runpath, 'ldd not found:', evidence['ldd_not_found'])
PY
fi
exit "$result"
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((HERE / "SNAPSHOT_FILES.json").read_text())
    actual = {str(p.relative_to(HERE / "snapshot")): sha(p) for p in (HERE / "snapshot").rglob("*") if p.is_file()}
    if actual != manifest["files"]:
        raise SystemExit("local snapshot differs from SNAPSHOT_FILES.json")
    identity = manifest["identity_sha256"]
    remote = f"/home/jchen/g5k/blackwell_build_20261113_{identity[:12]}"
    if not args.execute:
        print(json.dumps({"status": "PREVIEW_ONLY", "remote": remote, "module": MODULE, "files": len(actual),
                          "identity_sha256": identity}, indent=1))
        return 0
    output = HERE / "build"
    output.mkdir(exist_ok=False)
    archive = output / "snapshot.tar.gz"
    with tarfile.open(archive, "w:gz") as package:
        package.add(HERE / "SNAPSHOT_FILES.json", arcname="SNAPSHOT_FILES.json")
        for name in sorted(actual):
            package.add(HERE / "snapshot" / name, arcname=f"snapshot/{name}", recursive=False)
    receipt = {"status": "STARTED", "host": HOST, "remote": remote, "module": MODULE, "snapshot_identity_sha256": identity,
               "archive_sha256": sha(archive), "scope": "front-end compile only; no application/GPU/job invocation"}

    def run(command, name, payload=None):
        with (output / name).open("wb") as log:
            result = subprocess.run(command, input=payload, stdout=log, stderr=subprocess.STDOUT, check=False)
        receipt[name] = {"exit_code": result.returncode, "sha256": sha(output / name)}
        (output / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
        return result.returncode

    init = b'set -euo pipefail\ncase "$1" in /home/jchen/g5k/blackwell_build_20261113_*) ;; *) exit 2;; esac\nmkdir -m 700 "$1"\n'
    if run(SSH + [shlex.join(["bash", "-s", "--", remote])], "init.log", init):
        raise SystemExit("private directory creation refused (exists?); nothing overwritten")
    if run(SCP + [str(archive), f"{HOST}:{remote}/snapshot.tar.gz"], "upload.log"):
        raise SystemExit("upload failed")
    result = run(SSH + [shlex.join(["bash", "-l", "-s", "--", remote, sha(archive), MODULE])], "compile_remote.log", REMOTE.encode())
    (output / "returned").mkdir()
    run(SCP + ["-r", f"{HOST}:{remote}/build-sm120", str(output / "returned")], "fetch.log")
    receipt["status"] = "COMPILED_ONLY_NOT_GPU_VALIDATED" if result == 0 else "COMPILE_FAILED_NO_GPU_INVOCATION"
    receipt["snapshot_unchanged_after_compile"] = all(sha(HERE / "snapshot" / n) == h for n, h in manifest["files"].items())
    (output / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({"status": receipt["status"], "remote": remote}, indent=1))
    return result


if __name__ == "__main__":
    raise SystemExit(main())
