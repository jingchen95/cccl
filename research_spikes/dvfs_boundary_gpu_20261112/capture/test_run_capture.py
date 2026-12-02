# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Small CPU wiring checks. No helper or GPU application is executed."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_capture as capture


class CaptureTests(unittest.TestCase):
    def test_preview_never_loads_runtime_tools_or_queries_node(self):
        with patch("sys.argv", ["run_capture.py"]), patch.object(capture, "tools", side_effect=AssertionError("runtime loaded")), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(capture.main(), 0)
        document = json.loads(out.getvalue())
        self.assertEqual(document["application_processes"], 13)
        self.assertFalse(document["gpu_execution"])

    def test_fixed_plans_are_accepted_by_existing_process_and_evidence_readers(self):
        api = capture.tools()
        with tempfile.TemporaryDirectory() as td:
            fingerprints = {}
            for step in capture.schedule():
                if step["tool"] != "driver":
                    api["profiler"].check_config(step["config"])
                    continue
                path = Path(td) / (step["name"] + ".csv")
                capture.write_plan(path, step["config"], *step["clocks"])
                api["driver"].check_plan(path, step["config"])
                tasks, switches, fingerprint = api["evidence"].read_plan(path, step["config"])
                self.assertEqual(len(tasks), step["config"]["batches"] * 3 * step["config"]["propagation_steps"])
                self.assertEqual(len(switches), 0 if step["clocks"][0] == step["clocks"][1] else 2 * step["config"]["batches"] - 4)
                key = (step["config"]["rows"], step["config"]["propagation_steps"])
                if key in fingerprints:
                    self.assertEqual(fingerprint, fingerprints[key])
                fingerprints[key] = fingerprint

    def fixture(self, root, *, failed_child=None, failed_evidence=False, failed_numeric=False):
        root = root.resolve()
        api = capture.tools()
        process = api["driver"]
        files = {}
        for name in ("driver_binding", "profiler_binding", "probe_binding", "nvidia_smi", "driver.cu", "driver_binary", "profiler_binary", "receipt", "dependencies"):
            path = root / name
            path.write_text("CPU wiring fixture only\n")
            files[name] = path
        profile_root = root / "profiler"
        for name in ("src/operator_profiler.cu", "src/build_sm80.sh", "tools/parse_profile.py", "tools/reference_ops.py"):
            path = profile_root / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text("CPU wiring fixture\n")
        reference = root / "reference.py"
        reference.write_text("def compare_directory(path):\n return {'status':'PASS','scope':'CPU_WIRING_FIXTURE'}\n")
        args = argparse.Namespace(output=root / "capture", profiler_root=profile_root, allocation_budget_seconds=7200)
        for name in ("driver_binding", "profiler_binding", "probe_binding", "nvidia_smi"):
            setattr(args, name, files[name]); setattr(args, name + "_sha256", process.sha(files[name]))
        node = {"devices": [{"cuda_index": gpu, "uuid": f"GPU-CPU-{gpu}", "pci_bus_id": f"0000:0{gpu+1}:00.0",
                              "cuda_memory_total_bytes": 40 << 30} for gpu in range(4)]}
        calls = []

        def query(_api, _binding, output, _ttl):
            path = output / "node.json"; process.dump(path, node)
            return path, node

        def collect(contract, _sha, wrapper, **_kwargs):
            step = wrapper.parent.name; calls.append(step)
            wrapper.mkdir(); (wrapper / "application").mkdir()
            outcome = {"application_returncode": 7 if step == failed_child else 0, "wrapper_exit_code": 7 if step == failed_child else 0}
            process.dump(wrapper / "process_result.json", outcome)
            doc = process.load_json(contract)
            if "plan" in doc:
                (wrapper / "plan.csv").write_bytes(Path(doc["plan"]["path"]).read_bytes())
            return outcome

        driver_bind = {"driver_source": files["driver.cu"], "binary": files["driver_binary"]}
        profile_bind = {"source": profile_root / "src/operator_profiler.cu", "binary": files["profiler_binary"],
                        "build_receipt": files["receipt"], "dependency_manifest": files["dependencies"]}
        checks = dict(status="FAIL" if failed_numeric else "PASS", comparisons=[{"operator": name} for name in ("spmm", "gemm", "init")])
        with_patches = [
            patch.object(capture, "query_node", query),
            patch.object(process, "check_binding", return_value=driver_bind),
            patch.object(process, "run_contract", side_effect=collect),
            patch.object(api["profiler"], "check_binding", return_value=profile_bind),
            patch.object(api["profiler"], "collect", side_effect=collect),
            patch.object(api["adapter"], "source_compatibility", return_value={"status": "CPU_WIRING_ONLY"}),
            patch.object(api["adapter"], "load_profiler", return_value=(None, SimpleNamespace(compare_dump=lambda _path: checks))),
            patch.object(api["adapter"], "bind_run", side_effect=lambda path: {"directory": str(path / "application")}),
            patch.object(api["adapter"], "adapt", side_effect=lambda _expect, output, **_kw: self.partial(output, process)),
            patch.object(api["evidence"], "validate_run", return_value={"status": "INVALID_RUN_EVIDENCE" if failed_evidence else "VALID_RUN_EVIDENCE", "synthetic": True}),
            patch.object(api["evidence"], "compare_verification_runs", return_value={"status": "VERIFIED_OUTPUT_EQUIVALENCE", "synthetic": True}),
        ]
        return args, api, calls, with_patches

    @staticmethod
    def partial(output, process):
        output.mkdir(); doc = {"status": "OPERATOR_COMPONENTS_PENDING_AUXILIARY", "synthetic_fixture": True}
        process.dump(output / "operator_components.json", doc)
        return doc

    def run_fixture(self, root, **kwargs):
        args, api, calls, contexts = self.fixture(root, **kwargs)
        from contextlib import ExitStack
        with ExitStack() as stack:
            for context in contexts: stack.enter_context(context)
            try:
                result = capture.execute_capture(args, api)
            except Exception as error:
                return args, calls, error
        return args, calls, result

    def test_same_allocation_wiring_and_nonformal_final_state(self):
        with tempfile.TemporaryDirectory() as td:
            args, calls, result = self.run_fixture(Path(td))
            self.assertFalse(isinstance(result, Exception), result)
            self.assertEqual(calls, [step["name"] for step in capture.schedule()])
            self.assertEqual(result["status"], "CAPTURED_NOT_FROZEN")
            self.assertFalse(result["formal_result"])
            self.assertFalse(result["real_campaign_freeze"])
            self.assertEqual(len(result["steps"]), 13)

    def test_first_child_failure_stops_remaining_stages(self):
        with tempfile.TemporaryDirectory() as td:
            args, calls, error = self.run_fixture(Path(td), failed_child="profiler_tiny_64_4_8")
            self.assertIsInstance(error, RuntimeError)
            self.assertEqual(calls, ["profiler_tiny_64_4_8"])
            result = json.loads((args.output / "capture_status.json").read_text())
            self.assertEqual(result["status"], "CAPTURE_FAILED")
            self.assertEqual(result["steps"][0]["status"], "FAILED")

    def test_failed_independent_numerics_blocks_profile_collection(self):
        with tempfile.TemporaryDirectory() as td:
            _, calls, error = self.run_fixture(Path(td), failed_numeric=True)
            self.assertIsInstance(error, RuntimeError)
            self.assertEqual(calls, ["profiler_tiny_64_4_8"])

    def test_driver_evidence_failure_blocks_long_profile(self):
        with tempfile.TemporaryDirectory() as td:
            _, calls, error = self.run_fixture(Path(td), failed_evidence=True)
            self.assertIsInstance(error, RuntimeError)
            self.assertEqual(calls[-1], "driver_tiny_k8_static")
            self.assertNotIn("operator_full_grid", calls)


if __name__ == "__main__":
    unittest.main()
