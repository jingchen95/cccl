# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Targeted CPU checks of the private chain's build-manifest gate (chain/tools/snapshot.py). SYNTHETIC build roots only;
no GPU binary is executed. The fixed_cpu 47+16 suite is not rerun; only the changed entry gate is exercised."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
CHAIN = HERE / "chain"
SNAPSHOT = CHAIN / "tools" / "snapshot.py"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class BuildBindingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="bw_build_gate_")
        self.addCleanup(self.temporary.cleanup)
        base = Path(self.temporary.name).resolve()
        self.root = base / "build_root"
        files = {"snapshot/src/planned_cholesky.cu": "// SYNTHETIC source\n", "snapshot/build_sm120.sh": "# SYNTHETIC\n",
                 "SNAPSHOT_FILES.json": "{}\n", "build-sm120/build_config.txt": "compile_flags=SYNTHETIC\n",
                 "build-sm120/planned_cholesky": "SYNTHETIC binary, never executed\n"}
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        header = self.root / "snapshot/cccl/cudax/include/x.cuh"
        header.parent.mkdir(parents=True)
        header.write_text("// SYNTHETIC header\n")
        self.toolkit = base / "toolkit_header.h"
        self.toolkit.write_text("// SYNTHETIC toolkit header\n")
        self.binary = self.root / "build-sm120/planned_cholesky"
        self.document = {"schema_version": 1, "kind": "blackwell_cholesky_build_manifest", "status": "COMPILED_ONLY_NOT_GPU_VALIDATED",
                         "binary_sha256": sha(self.binary), "build_root": str(self.root), "architecture": {"elf_sm_120": True},
                         "build_files": {name: sha(self.root / name) for name in files},
                         "dependencies": {"snapshot": {"cccl/cudax/include/x.cuh": sha(header)},
                                          "toolkit_and_system": {str(self.toolkit): sha(self.toolkit)}}}
        self.manifest = base / "BUILD_MANIFEST.json"
        self.write()
        self.out = base / "snapshot.json"
        self.env = dict(os.environ, BW_CPU_TREE=str(HERE / "cpu_tree"))

    def write(self):
        self.manifest.write_text(json.dumps(self.document))

    def verify(self, manifest_sha=None, binary_sha=None, manifest=True):
        argv = [sys.executable, "-I", str(SNAPSHOT), "verify", "--binary", str(self.binary),
                "--binary-sha", binary_sha or sha(self.binary), "--out", str(self.out)]
        if manifest:
            argv += ["--build-manifest", str(self.manifest), "--build-manifest-sha", manifest_sha or sha(self.manifest)]
        return subprocess.run(argv, capture_output=True, text=True, env=self.env)

    def recheck(self):
        code = (f"import sys; sys.path.insert(0, {str(CHAIN / 'tools')!r}); import snapshot; "
                f"print(snapshot.check({str(self.out)!r}) or 'OK')")
        return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env=self.env).stdout

    def test_bound_build_accepted_at_entry_and_rechecked_later(self):
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        snap = json.loads(self.out.read_text())
        self.assertEqual(snap["build_manifest"], {"path": str(self.manifest), "sha256": sha(self.manifest)})
        self.assertEqual(self.recheck().strip(), "OK")
        (self.root / "snapshot/cccl/cudax/include/x.cuh").write_text("// changed after entry\n")
        self.assertIn("build input", self.recheck())

    def test_identity_gaps_refused(self):
        self.assertIn("not the declared full sha256", self.verify(manifest_sha="0" * 64).stdout)
        self.document["binary_sha256"] = "1" * 64
        self.write()
        self.assertIn("is not the executor", self.verify().stdout)
        self.document["binary_sha256"] = sha(self.binary)
        self.document["dependencies"]["toolkit_and_system"] = {str(self.toolkit) + ".missing": "2" * 64}
        self.write()
        self.assertIn("toolkit/system header", self.verify().stdout)
        self.document["dependencies"]["toolkit_and_system"] = {str(self.toolkit): sha(self.toolkit)}
        self.document["status"] = "COMPILE_FAILED_NO_GPU_INVOCATION"
        self.write()
        self.assertIn("kind/status", self.verify().stdout)
        (self.root / "snapshot/src/planned_cholesky.cu").write_text("// another source\n")
        self.assertIn("build input", self.verify().stdout)
        self.assertIn("no build manifest", self.verify(manifest=False).stdout)

    def test_real_manifest_is_self_consistent(self):
        manifest = json.loads((HERE / "build/BUILD_MANIFEST.json").read_text())
        returned = HERE / "build/returned/build-sm120"
        self.assertEqual(sha(returned / "planned_cholesky"), manifest["binary_sha256"])
        self.assertEqual(manifest["dependency_count"], len(manifest["dependencies"]["snapshot"]) + len(manifest["dependencies"]["toolkit_and_system"]))
        files = json.loads((HERE / "SNAPSHOT_FILES.json").read_text())["files"]
        self.assertTrue(all(files[k] == v for k, v in manifest["dependencies"]["snapshot"].items()))
        for name, digest in manifest["build_files"].items():
            local = {"SNAPSHOT_FILES.json": HERE / "SNAPSHOT_FILES.json", "host_compiler_resolution.json": HERE / "build/returned/host_compiler_resolution.json"}.get(
                name, HERE / "snapshot" / name[len("snapshot/"):] if name.startswith("snapshot/") else HERE / "build/returned" / name)
            self.assertEqual(sha(local), digest, name)


if __name__ == "__main__":
    unittest.main()
