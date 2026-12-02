# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Four CPU wiring checks; all fixture receipts are synthetic, no ELF execution."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("continuation", HERE / "run_capture.py")
CAPTURE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CAPTURE)
PROCESS = CAPTURE.module("continuation_test_process", HERE.parent / "runner/process/run_contract.py")


class ContinuationTests(unittest.TestCase):
    def fixture(self, root, *, failed_numeric=False):
        root = root.resolve()
        prior_results = root / "prior/results_2248600"
        prior_results.mkdir(parents=True)
        source, binary = root / "driver.cu", root / "CPU_FIXTURE_NOT_AN_ELF"
        source.write_text("synthetic fixture source\n")
        binary.write_text("synthetic fixture executable identity only\n")
        source.with_name("reference.py").write_text("# synthetic fixture reference identity only\n")
        helper = root / "prefix/revalidate_frontend.py"
        helper.parent.mkdir()
        rounded = helper.with_name("validate_evidence_rounded.py")
        rounded.write_bytes((HERE.parent / "capture_analysis_2248600/validate_evidence_rounded.py").read_bytes())
        steps = CAPTURE.original_schedule()[:4]
        report = {"status": "REVALIDATED_TINY_EVIDENCE_ONLY", "formal_result": False, "gpu_executed": False,
                  "validator": {"path": str(rounded), "sha256": PROCESS.sha(rounded)}, "runs": {}}
        for step in steps:
            directory = prior_results / step["name"]
            wrapper = directory / "run"
            (wrapper / "application").mkdir(parents=True)
            (directory / "evidence.json").write_text('{"scope":"SYNTHETIC_CPU_FIXTURE"}\n')
            if step["tool"] == "driver":
                policy = "static" if step["clocks"][0] == step["clocks"][1] else "dynamic"
                expected = dict(config=step["config"], source_sha256=PROCESS.sha(source), binary_sha256=PROCESS.sha(binary))
                PROCESS.dump(directory / "expected.json", expected)
                report["runs"][policy] = dict(wrapper_dir=str(wrapper), expected=expected,
                                              expected_file=PROCESS.reference(directory / "expected.json"),
                                              original_evidence=PROCESS.reference(directory / "evidence.json"),
                                              evidence_status="VALID_RUN_EVIDENCE", numeric_status="PASS")
        report_path = helper.parent / "SYNTHETIC_REPORT.json"
        PROCESS.dump(report_path, report)
        helper.write_text('''import json
from pathlib import Path
def run(capture_root, output):
    output.mkdir()
    report=json.loads(Path(__file__).with_name("SYNTHETIC_REPORT.json").read_text())
    for policy in ("static","dynamic"):
        (output/(policy+"_reference.json")).write_text('{"status":"PASS","scope":"SYNTHETIC_CPU_FIXTURE"}')
    (output/"REVALIDATION.json").write_text(json.dumps(report))
    return report
''')
        status = prior_results / "capture_status.json"
        PROCESS.dump(status, {"status": "CAPTURE_FAILED", "formal_result": False,
                              "error": "synthetic switch timing/cost inconsistent",
                              "steps": [{"name": step["name"], "status": "CAPTURED_VALIDATED_NOT_FROZEN" if i < 3 else "FAILED"}
                                        for i, step in enumerate(steps)]})
        args = argparse.Namespace(prior_capture_status=status, prior_capture_status_sha256=PROCESS.sha(status),
                                  prior_revalidation=report_path, prior_revalidation_sha256=PROCESS.sha(report_path),
                                  prefix_revalidator=helper, prefix_revalidator_sha256=PROCESS.sha(helper),
                                  profiler_root=root / "profiler")
        profile_source = root / "operator_profiler.cu"
        profile_source.write_text("synthetic profiler source\n")
        profile = {"source": profile_source, "binary": binary}
        calls = []
        reference_ops = SimpleNamespace(
            key_values=lambda _path: {"profiler_source_sha256": PROCESS.sha(profile_source)},
            compare_dump=lambda path: {"status": "FAIL" if failed_numeric else "PASS",
                                       "comparisons": [{"operator": op} for op in ("spmm", "gemm", "init")]})
        def raw_check(_base, record, *_args, **_kwargs):
            calls.append("raw_check")
            return Path(record["wrapper"]) / "application"
        adapter = SimpleNamespace(load_profiler=lambda _root: (None, reference_ops),
                                  bind_run=lambda wrapper: {"wrapper": str(wrapper)}, run_evidence=raw_check,
                                  command_options=lambda *_args, **_kwargs: calls.append("command_check"))
        api = {"driver": PROCESS, "adapter": adapter, "evidence": SimpleNamespace(__file__=str(rounded))}
        output = root / "new_capture"
        output.mkdir()
        return args, api, profile, output, {"driver_source": source, "binary": binary}, calls

    def test_exact_nine_stages_and_unmodified_configs(self):
        original = CAPTURE.original_schedule()
        self.assertEqual(CAPTURE.schedule(), original[4:])
        self.assertEqual(len(CAPTURE.schedule()), 9)
        self.assertEqual(sum(step["timeout_seconds"] for step in CAPTURE.schedule()), 6120)
        self.assertFalse(set(step["name"] for step in CAPTURE.schedule()) & set(step["name"] for step in original[:4]))

    def test_changed_prefix_fails_before_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            args, *_ = self.fixture(Path(td))
            args.prior_capture_status.write_text(args.prior_capture_status.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "prior_capture_status SHA differs"):
                CAPTURE.read_prior_prefix(args, PROCESS)

    def test_recomputed_seeds_cover_k8_and_two_profiler_shapes(self):
        with tempfile.TemporaryDirectory() as td:
            args, api, profile, output, driver, calls = self.fixture(Path(td))
            steps, receipt, bindings = CAPTURE.read_prior_prefix(args, PROCESS)
            wrappers, gates, reused = CAPTURE.reuse_prefix(args, api, profile, output, steps, receipt, driver)
            self.assertEqual(len(wrappers), 2)
            self.assertEqual(set(gates), {(8, "static"), (8, "dynamic")})
            self.assertEqual(len(reused), 4)
            self.assertEqual(calls, ["raw_check", "command_check"] * 2)
            self.assertTrue(all(row["status"] == "REUSED_TINY_REVALIDATED_CPU" for row in reused))
            self.assertEqual(set(bindings), {"prior_capture_status", "prior_revalidation", "prefix_revalidator"})

    def test_failed_profiler_tiny_check_stops_seeding(self):
        with tempfile.TemporaryDirectory() as td:
            args, api, profile, output, driver, _ = self.fixture(Path(td), failed_numeric=True)
            steps, receipt, _ = CAPTURE.read_prior_prefix(args, PROCESS)
            with self.assertRaisesRegex(RuntimeError, "profiler tiny independent comparison failed"):
                CAPTURE.reuse_prefix(args, api, profile, output, steps, receipt, driver)


if __name__ == "__main__":
    unittest.main()
