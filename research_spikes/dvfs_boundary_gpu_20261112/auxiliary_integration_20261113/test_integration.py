# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""One actual evidence-reader integration and rejection, on CPU fixtures only."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import build_request as builder
import timestamp_precision as precision

ROOT = Path(__file__).resolve().parent.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


fixtures = load("capture_aux_fixture", ROOT / "auxiliary/tests/fixtures.py")
aux = load("capture_aux_reader", ROOT / "auxiliary/read_auxiliary.py")


class CaptureAuxiliaryIntegration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="aux_capture_integration_")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.capture = self.base / "capture"; self.capture.mkdir()
        self.ids = fixtures.identity(self.base / "identity")
        tiny = fixtures.make_tiny_gate(self.base / "tiny", self.ids)
        stage = self.capture / "dynamic_trace_k8"; stage.mkdir()
        expected = fixtures.make_run(stage / "run", self.ids, tiny=tiny, stage="diagnostic")
        fixtures.save_json(stage / "expected.json", expected)
        receipt = fixtures.gate.validate_run(stage / "run", expected)
        self.assertEqual(receipt["status"], "VALID_RUN_EVIDENCE", receipt)
        evidence = fixtures.save_json(stage / "evidence.json", receipt)
        fixtures.save_json(self.capture / "capture_status.json", {
            "schema_version": 1, "status": "CAPTURED_NOT_FROZEN", "formal_result": False,
            "real_campaign_freeze": False, "synthetic": True,
            "steps": [{"name": stage.name, "tool": "driver", "mode": "diagnostic",
                       "status": "CAPTURED_VALIDATED_NOT_FROZEN", "evidence": evidence}]})

    def construct(self):
        self.request = self.base / "aux_request.json"
        return builder.build_request(self.capture, self.ids["approved"]["path"], fixtures.VALIDATOR,
                                     self.request, allow_synthetic=True)

    def test_actual_reader_revalidates_capture_layout_and_tiny_gate(self):
        result = self.construct()
        self.assertEqual(result["included_runs"], ["dynamic_trace_k8"])
        observations = aux.read_auxiliary(self.request, builder.sha(self.request))
        self.assertEqual(observations["status"], "SYNTHETIC_AUXILIARY_OBSERVATIONS")
        self.assertFalse(observations["formal_result"])
        self.assertTrue(observations["shared_pull"]["records"])
        self.assertTrue(observations["switches"]["records"])
        self.assertEqual(observations["not_derivable"]["idle_power"]["status"], "MISSING_EVIDENCE")

    def test_changed_run_after_construction_is_rejected_by_actual_reader(self):
        self.construct()
        path = self.capture / "dynamic_trace_k8/run/application/raw_runs.csv"
        path.write_text(path.read_text().replace("100.0", "101.0"))
        result = aux.observe(self.request, builder.sha(self.request))
        self.assertEqual(result["status"], "AUXILIARY_READ_STOPPED")

    def test_ten_second_printing_can_fail_existing_tolerance_but_be_consistent(self):
        start = float(format(10000.04, ".6g"))
        end = float(format(10008.06, ".6g"))
        cost = float(format(10008.06 - 10000.04, ".6g"))
        old_tolerance = 5e-6 * max(start, end, cost, 1)
        self.assertGreater(abs(end - start - cost), old_tolerance)
        self.assertTrue(precision.switch_precision(start, end, cost)["consistent_with_printed_precision"])

    def test_query_bound_retains_nominal_and_marks_ambiguous_post_return(self):
        certain = precision.lag_precision(10008.1, 10009.2, 10009.3)
        self.assertAlmostEqual(certain["conservative_observed_lag_upper_ms"],
                               certain["original_nominal_lag_ms"] + .05)
        self.assertTrue(certain["eligible_without_rounding_ambiguity"])
        ambiguous = precision.lag_precision(10008.1, 10008.11, 10008.12)
        self.assertFalse(ambiguous["certain_post_return_query"])
        self.assertFalse(ambiguous["eligible_without_rounding_ambiguity"])
        self.assertEqual(precision.rounding_interval(1000)["quantum_ms"], .01)


if __name__ == "__main__":
    unittest.main()
