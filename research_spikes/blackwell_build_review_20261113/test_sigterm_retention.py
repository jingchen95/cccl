#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""One CPU smoke check of the actual runner's SIGTERM retention trap."""
import os
from pathlib import Path
import shlex
import signal
import subprocess
import tempfile
import time
import unittest


HERE = Path(__file__).resolve().parent


class SigtermRetention(unittest.TestCase):
    def test_sigterm_retains_partial_outputs_and_exit_status(self):
        runner = (HERE / "patched/run_chol_blackwell.sh").read_text()
        start = runner.index("reset_clocks() {")
        end = runner.index("trap 'exit 143' TERM", start) + len("trap 'exit 143' TERM")
        trap_body = runner[start:end]
        with tempfile.TemporaryDirectory(prefix="bw-retention-") as directory:
            base = Path(directory)
            output = base / "output"
            temporary = base / "temporary"
            ready = base / "ready"
            (output / "runs").mkdir(parents=True)
            (temporary / "plan_a").mkdir(parents=True)
            (temporary / "plan_a/partial.csv").write_text("region,status\n17,incomplete\n")
            (temporary / "partial.log").write_text("partial application diagnostics\n")
            harness = base / "harness.sh"
            harness.write_text(
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                + "output_dir=" + shlex.quote(str(output)) + "\n"
                + "temporary_dir=" + shlex.quote(str(temporary)) + "\n"
                + "all_gpus=not-a-gpu\n"
                + "sudo-g5k() { if [[ $1 == nvidia-smi ]]; then return 0; fi; \"$@\"; }\n"
                + trap_body + "\n"
                + "printf ready > " + shlex.quote(str(ready)) + "\n"
                + "while :; do sleep 0.02; done\n"
            )
            child = subprocess.Popen(["bash", str(harness)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, start_new_session=True)
            try:
                deadline = time.monotonic() + 3
                while not ready.exists() and time.monotonic() < deadline and child.poll() is None:
                    time.sleep(0.01)
                self.assertTrue(ready.exists(), "actual retention trap was not installed")
                os.kill(child.pid, signal.SIGTERM)
                stdout, stderr = child.communicate(timeout=3)
                self.assertEqual(child.returncode, 143, (stdout, stderr))
                self.assertEqual((output / "runs/partial.log").read_text(), "partial application diagnostics\n")
                self.assertEqual((output / "runs/plan_a/partial.csv").read_text(), "region,status\n17,incomplete\n")
                self.assertFalse(temporary.exists(), "temporary files can be removed after successful retention")
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.communicate()


if __name__ == "__main__":
    unittest.main()
