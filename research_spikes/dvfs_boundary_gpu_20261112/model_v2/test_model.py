# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Small SYNTHETIC wiring/model checks; no executable/GPU is invoked."""
import csv
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

from model import Blocked, Inputs, KS, MATH, Model, OP_FIELDS, reference
from prepare import prepare


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")
    return reference(path)


class Fixture:
    def __init__(self, base):
        self.base = Path(base)
        self.shape = dict(rows=64, nnz_per_row=4, features=8, batches=8, gpus=4, slots_per_gpu=2)
        self.grid = [0, 1005, 1275, 1410]
        for name in ("driver.cu", "driver.bin", "producer.cu", "producer.bin", "raw.txt"):
            (self.base / name).write_text("SYNTHETIC identity only, never executed: " + name)
        self.identity = dict(source_sha256=reference(self.base / "driver.cu")["sha256"],
                             binary_sha256=reference(self.base / "driver.bin")["sha256"])
        approved = dump(self.base / "approved.json", dict(kind="boundary_approved_runtime",
                        status="SYNTHETIC_APPROVED_COMPILE_IDENTITY", **self.identity))
        runtime = dump(self.base / "runtime.json", dict(synthetic=True, driver_source=reference(self.base / "driver.cu"),
                                                       binary=reference(self.base / "driver.bin")))
        self.operator_rows = []
        points = {0: ((.9, 39), (1.5, 89), (.1, 2)), 1005: ((1, 20), (3, 70), (.2, 1)),
                  1275: ((.95, 30), (2, 80), (.15, 1.5)), 1410: ((.9, 40), (1.5, 90), (.1, 2))}
        for f in self.grid:
            for kind, (t, e) in zip(("spmm", "gemm", "init"), points[f]):
                for i in range(4):
                    ops = 1 if i == 0 else 20000
                    self.operator_rows.append(dict(zip(OP_FIELDS, (kind, f, i, int(i == 0), ops, ops * t, ops * e))))
        files = {"driver_source": reference(self.base / "driver.cu"), "driver_binary": reference(self.base / "driver.bin"),
                 "profiler_source": reference(self.base / "producer.cu"), "profiler_binary": reference(self.base / "producer.bin")}
        expectation = dump(self.base / "expectation.json", dict(files=files))
        self.operator = dict(status="SYNTHETIC_OPERATOR_COMPONENTS_PENDING_AUXILIARY", synthetic=True, math=MATH,
                             driver_identity=self.identity, operator_shape=dict(rows=64, nnz=4, features=8), grid_mhz=self.grid,
                             measured_windows=3, minimum_operator_window_ms=1000, expectation=expectation,
                             producer_bindings=files, original_profile_outputs=[reference(self.base / "raw.txt")],
                             source_compatibility=dict(generator_sha256={k: "synthetic" for k in
                                  ("initialize_graph", "initialize_weights", "initialize_input", "harmonic")},
                                  normalized_calls={"gemm": "F,N,F", "spmm": "row-major"}))
        config = dict(self.shape, propagation_steps=8, dense_steps=16)
        shape = "/".join(f"{k}={v}" for k, v in config.items())
        expected = dump(self.base / "expected.json", dict(**self.identity, stage="calibration"))
        evidence = dump(self.base / "evidence.json", dict(status="SYNTHETIC evidence placeholder"))
        self.aux = dict(status="SYNTHETIC_AUXILIARY_OBSERVATIONS", synthetic=True, approved_driver_identity=self.identity,
                        inputs=dict(approved_runtime=approved, runs=[dict(configuration=config, expected=expected,
                                    receipt=evidence, read_files_sha256={str(self.base / "raw.txt"): reference(self.base / "raw.txt")["sha256"]},
                                    revalidated_evidence_sha256={})]),
                        shared_pull=dict(groups=[dict(shape=shape, gpu=g, requested_mhz_during_pull=1410,
                                         measured_values_ms=[.3 * g] * 2, median_ms=.3 * g, measured_count=2) for g in range(4)]),
                        switches=dict(groups_by_direction=[dict(shape=shape, gpu=g, direction=d, measured_count=3,
                                      request_return_median_ms=.05, lag_status="FIRST_MATCH_UPPER_BOUND",
                                      lag_upper_bound_median_ms=.01) for g in range(4) for d in ("up", "down")]))
        power = Path(__file__).resolve().parents[2] / "region_scheduler_sim/platforms.py"
        self.request = dict(schema_version=1, kind="boundary_model_v2_request", synthetic=True, shape=self.shape,
                            approved_runtime=approved, runtime_binding=runtime, historical_idle_source=reference(power))
        self.path = self.base / "request.json"
        self.refresh()

    def refresh(self):
        path = self.base / "operator_windows.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, OP_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.operator_rows)
        self.operator["output_files"] = {path.name: reference(path)}
        self.request["operator_components"] = dump(self.base / "operator_components.json", self.operator)
        self.request["auxiliary_observations"] = dump(self.base / "observations.json", self.aux)
        dump(self.path, self.request)

    def load(self):
        return Inputs(self.path, allow_synthetic=True)


class ModelChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="boundary_model_v2_")
        self.addCleanup(self.temp.cleanup)
        self.fixture = Fixture(self.temp.name)

    def test_scoring_uses_host_board_costs_and_idle_tail_once(self):
        inputs = self.fixture.load()
        model = Model(inputs, 8)
        fs, fg = [1005] * 4, [1410] * 4
        local = [model.local(g, fs[g], fg[g]) for g in range(4)]
        result = model.score(fs, fg)
        expected_time = .9 + 2 * (.2 + 8 * 1 + 16 * 1.5) + 3 * .05
        self.assertAlmostEqual(result["time_ms"], expected_time)
        self.assertAlmostEqual(result["energy_mj"], sum(v["energy_mj"] + 112 * (expected_time - v["time_ms"]) for v in local))
        self.assertAlmostEqual(model.score(fs, fg, lag_sensitivity=True)["time_ms"] - result["time_ms"], .03)
        self.assertAlmostEqual(inputs.operator["init", 1275][0], .15)

    def test_exact_static_includes_unlocked_and_matches_cartesian(self):
        model = Model(self.fixture.load(), 8)
        ref = model.score([1410] * 4, [1410] * 4)
        for slack in (0, .10, .5):
            deadline = ref["time_ms"] * (1 + slack)
            candidates = []
            for clocks in product(self.fixture.grid, repeat=4):
                score = model.score(list(clocks), list(clocks))
                if score["time_ms"] <= deadline:
                    candidates.append(score["energy_mj"])
            exact = model.exact_static(deadline)
            self.assertAlmostEqual(exact["prediction"]["energy_mj"], min(candidates))
        self.assertIn(0, model.exact_static(ref["time_ms"])["fs"])
        model.score([0, 1410, 0, 1410], [0, 1410, 0, 1410])

    def test_missing_real_data_never_creates_output_or_fills_costs(self):
        output = self.fixture.base / "draft"
        with self.assertRaises(Blocked):
            prepare(self.fixture.path, output)
        self.assertFalse(output.exists())
        (self.fixture.base / "operator_windows.csv").unlink()
        with self.assertRaises(Blocked):
            prepare(self.fixture.path, output, allow_synthetic=True)
        self.assertFalse(output.exists())

    def test_bound_data_or_driver_change_invalidates_scoring(self):
        inputs = self.fixture.load()
        (self.fixture.base / "driver.cu").write_text("changed")
        with self.assertRaises(Blocked):
            inputs.recheck()
        with self.assertRaises(Blocked):
            self.fixture.load()

    def test_infeasible_dynamic_diagnostic_is_retained_not_promoted(self):
        for group in self.fixture.aux["switches"]["groups_by_direction"]:
            group["request_return_median_ms"] = 1000
        self.fixture.refresh()
        document = prepare(self.fixture.path, self.fixture.base / "draft", allow_synthetic=True)
        ids = {p["id"] for p in document["plans"]}
        for role in document["roles"]:
            self.assertIsNone(role["dynamic_pick"])
            self.assertIn(role["dynamic_diagnostic"], ids)
            self.assertEqual(role["dynamic_diagnostic_status"], "predicted_late")
            self.assertIn(role["mean_control"], ids)

    def test_all_k_budgets_margin_roles_and_global_orders(self):
        output = self.fixture.base / "draft"
        document = prepare(self.fixture.path, output, allow_synthetic=True)
        self.assertEqual(document["status"], "DRAFT_NOT_FROZEN")
        self.assertEqual(len(document["roles"]), 12)
        self.assertEqual(set(document["reference_by_k"]), {str(k) for k in KS})
        self.assertEqual(document["budget"]["processes"], 5 * len(document["plans"]))
        ids = {p["id"] for p in document["plans"]}
        for order in document["block_orders"].values():
            self.assertEqual(set(order), ids)
            self.assertEqual(len(order), len(ids))
        for k in KS:
            for slack in (.05, .10):
                roles = [r for r in document["roles"] if r["k"] == k and r["slack"] == slack]
                self.assertEqual(roles[0]["predicted_deadline_ms"], roles[1]["predicted_deadline_ms"])
                self.assertIn(roles[0]["static_pick"], ids)
        with self.assertRaises(FileExistsError):
            prepare(self.fixture.path, output, allow_synthetic=True)

    def test_late_mean_and_negative_dynamic_results_remain_visible(self):
        document = prepare(self.fixture.path, self.fixture.base / "draft", allow_synthetic=True)
        by_id = {p["id"]: p for p in document["plans"]}
        role = next(r for r in document["roles"] if r["k"] == 8 and r["slack"] == .05 and r["prediction_margin"] == 0)
        self.assertIsNotNone(role["dynamic_pick"])
        self.assertGreater(by_id[role["mean_control"]]["prediction"]["time_ms"], role["predicted_deadline_ms"])
        for row in self.fixture.operator_rows:
            if row["kind"] == "spmm" and row["frequency_mhz"] in (1005, 1275):
                row["energy_mj"] *= 3
        self.fixture.refresh()
        document = prepare(self.fixture.path, self.fixture.base / "negative", allow_synthetic=True)
        for role in document["roles"]:
            self.assertIsNone(role["saving_threshold"])
            if role["dynamic_pick"]:
                self.assertEqual(role["portfolio_pick"], role["static_pick"])

    def test_missing_init_or_switch_direction_blocks(self):
        saved = list(self.fixture.operator_rows)
        self.fixture.operator_rows = [r for r in self.fixture.operator_rows if not (r["kind"] == "init" and r["frequency_mhz"] == 1275)]
        self.fixture.refresh()
        with self.assertRaises(Blocked):
            self.fixture.load()
        self.fixture.operator_rows = saved
        self.fixture.aux["switches"]["groups_by_direction"].pop()
        self.fixture.refresh()
        with self.assertRaises(Blocked):
            self.fixture.load()


if __name__ == "__main__":
    unittest.main()
