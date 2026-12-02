# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Four focused CPU checks against the first capture's actual switch records."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("rounded_evidence", HERE / "validate_evidence_rounded.py")
EVIDENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVIDENCE)
RUN = HERE.parent / "capture_deployment_20261113/watch_2248600/fetch_000026/results_2248600/driver_tiny_k8_dynamic"


class SwitchRoundingTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((RUN / "expected.json").read_text())["config"]
        self.tasks, self.pattern, _ = EVIDENCE.read_plan(RUN / "run/plan.csv", self.config)
        self.rows = EVIDENCE.read_csv(RUN / "run/application/switches.csv", EVIDENCE.HEADERS["switches.csv"])
        self.raw = EVIDENCE.raw_checked(EVIDENCE.read_csv(RUN / "run/application/raw_runs.csv", EVIDENCE.HEADERS["raw_runs.csv"]), self.config, len(self.pattern))

    def test_actual_rounded_rows_keep_all_calls(self):
        result = EVIDENCE.switches_checked(self.rows, self.config, self.pattern, self.raw)
        self.assertEqual(sum(len(items) for items in result.values()), 60)

    def test_clearly_inconsistent_call_still_fails(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["cost_ms"] = str(float(rows[0]["cost_ms"]) + 0.01)
        with self.assertRaisesRegex(EVIDENCE.EvidenceError, "switch timing/cost inconsistent"):
            EVIDENCE.switches_checked(rows, self.config, self.pattern, self.raw)

    def test_nonfinite_and_negative_cost_still_fail(self):
        for cost in ("nan", "-1"):
            rows = copy.deepcopy(self.rows)
            rows[0]["cost_ms"] = cost
            with self.subTest(cost=cost), self.assertRaises(EVIDENCE.EvidenceError):
                EVIDENCE.switches_checked(rows, self.config, self.pattern, self.raw)

    def test_ten_second_quantization_is_bounded(self):
        begin, end, cost = 10000.0, 10008.1, 8.02
        self.assertLess(abs(end - begin - cost), EVIDENCE.switch_timing_tolerance(begin, end, cost))
        self.assertGreater(abs(end - begin - 8.5), EVIDENCE.switch_timing_tolerance(begin, end, 8.5))


if __name__ == "__main__":
    unittest.main()
