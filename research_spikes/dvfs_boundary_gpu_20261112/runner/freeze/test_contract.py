# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import copy
import csv
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

from costs import ASSUMPTIONS, AUX_FIELDS, Blocked, Costs, MATH, OPERATOR_FIELDS, Shape, sha
from draft import build_draft, csv_bytes, read_candidate, rows_for


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class Fixture:
    def __init__(self, base, *, gpus=4):
        self.base = Path(base)
        self.shape = Shape(k=2, m=4, rows=64, nnz=4, features=8, batches=2 * gpus, gpus=gpus)
        self.grid = [0, 1005, 1275, 1410]
        self.files = {}
        for name in ("driver_source", "driver_binary", "profiler_source", "profiler_binary", "adapter_source"):
            self.files[name] = self.base / name
            self.files[name].write_text(f"SYNTHETIC fixture {name}\n")
        self.files.update({name: self.base / f"{name}.{'csv' if name.endswith('windows') else 'json'}"
                           for name in ("operator_windows", "auxiliary_windows", "environment", "auxiliary_environment", "clock_diagnostics", "adapter_receipt")})
        self.driver = {"source_sha256": sha(self.files["driver_source"]), "binary_sha256": sha(self.files["driver_binary"])}
        points = {
            0: {"spmm": (.9, 39), "gemm": (1.5, 89), "init": (.1, 2)},
            1005: {"spmm": (1.0, 20), "gemm": (3.0, 70), "init": (.2, 1)},
            1275: {"spmm": (.95, 30), "gemm": (2.0, 80), "init": (.15, 1.5)},
            1410: {"spmm": (.9, 40), "gemm": (1.5, 90), "init": (.1, 2)},
        }
        self.operator_rows = []
        for frequency in self.grid:
            for kind in ("spmm", "gemm", "init"):
                time, energy = points[frequency][kind]
                operations = int(2000 / time) + 1
                for iteration in range(4):
                    count = 1 if iteration == 0 else operations
                    self.operator_rows.append(dict(zip(OPERATOR_FIELDS, (
                        kind, frequency, iteration, int(iteration == 0), count, time * count, energy * count))))
        self.aux_rows, directions = [], []
        for gpu in range(gpus):
            for frequency in self.grid:
                for component in ("shared_pull", "dispatch", "idle"):
                    for iteration in range(4):
                        self.aux_rows.append(dict(zip(AUX_FIELDS, (
                            component, gpu, frequency, "", iteration, int(iteration == 0), 1,
                            1 + .3 * gpu if component == "shared_pull" else .01 if component == "dispatch" else "",
                            5 + gpu if component == "shared_pull" else .1 if component == "dispatch" else "",
                            0, (2 if frequency == 0 else 5 + gpu + (1410 - frequency) / 200) if component == "idle" else ""))))
            for direction in ("up", "down"):
                for iteration in range(4):
                    self.aux_rows.append(dict(zip(AUX_FIELDS, (
                        "drain", gpu, 0, direction, iteration, int(iteration == 0), 1, .05, .1, .01, ""))))
                directions.append({"gpu": gpu, "direction": direction,
                                   "from_mhz": 1005 if direction == "up" else 1410,
                                   "to_mhz": 1410 if direction == "up" else 1005,
                                   "samples": 3, "lag_upper_ms": .01,
                                   "records": [{"iteration": i + 1, "request_ms": 0, "return_ms": .05, "first_match_end_ms": .06,
                                                "observed_mhz": 1410 if direction == "up" else 1005} for i in range(3)]})
        self.environment = {"math": MATH, "operator_shape": {"rows": 64, "nnz": 4, "features": 8},
                            "synthetic": True, "profiler_source_sha256": sha(self.files["profiler_source"]),
                            "profiler_binary_sha256": sha(self.files["profiler_binary"]),
                            "hardware": {"gpu_name": "SYNTHETIC A100", "gpu_uuid": "SYNTHETIC-GPU-0", "driver_version": "fixture",
                                         "cuda_runtime_version": "fixture", "cublas_version": "fixture", "cusparse_version": "fixture",
                                         "power_limit_w": 400}}
        self.clock = {"status": "SYNTHETIC_CLOCK_DIAGNOSTICS",
                      "interpretation": "first_matching_sample_is_an_upper_bound_not_instant_application",
                      "directions": directions}
        self.original = self.base / "original_profile_output.json"
        self.original.write_text('{"status":"SYNTHETIC original profiler fixture"}\n')
        self.auxiliary_receipt = self.base / "validated_auxiliary_run.json"
        self.auxiliary_receipt.write_text(json.dumps({"status": "SYNTHETIC_RUN_EVIDENCE", "driver_identity": self.driver,
                                                    "shape": self.shape.__dict__}))
        self.auxiliary_environment = {"status": "SYNTHETIC_AUXILIARY_EVIDENCE", "driver_identity": self.driver,
                                      "shape": self.shape.__dict__, "math": MATH}
        self.package = {
            "schema_version": 1, "status": "SYNTHETIC_COMPONENTS", "shape": self.shape.__dict__, "math": MATH,
            "units": {"time": "ms", "energy": "mJ", "power": "W", "clock": "MHz"},
            "assumptions": ASSUMPTIONS, "driver_identity": self.driver,
            "grid_mhz": self.grid, "actual_supported_mhz": self.grid[1:],
            "measured_windows": 3, "minimum_operator_window_ms": 1000,
            "idle_provenance": {"mode": "measured_each_workpoint", "scope": "synthetic per-GPU test points"},
        }
        self.path = self.base / "components.json"
        self.refresh()

    def refresh(self):
        write_csv(self.files["operator_windows"], OPERATOR_FIELDS, self.operator_rows)
        write_csv(self.files["auxiliary_windows"], AUX_FIELDS, self.aux_rows)
        self.files["environment"].write_text(json.dumps(self.environment))
        self.files["clock_diagnostics"].write_text(json.dumps(self.clock))
        self.auxiliary_environment["producer_run_receipts"] = [{"path": self.auxiliary_receipt.name, "sha256": sha(self.auxiliary_receipt)}]
        self.files["auxiliary_environment"].write_text(json.dumps(self.auxiliary_environment))
        inputs = {key: sha(path) for key, path in self.files.items()
                  if key not in ("adapter_receipt", "driver_source", "driver_binary")}
        self.files["adapter_receipt"].write_text(json.dumps({
            "status": "SYNTHETIC_ADAPTER", "files_sha256": inputs,
            "auxiliary_run_receipts_sha256": [sha(self.auxiliary_receipt)],
            "original_profile_outputs_sha256": [sha(self.original)]}))
        self.package["files"] = {key: {"path": path.name, "sha256": sha(path)} for key, path in self.files.items()}
        self.package["original_profile_outputs"] = [{"path": self.original.name, "sha256": sha(self.original)}]
        self.path.write_text(json.dumps(self.package))

    def load(self, **kwargs):
        return Costs(self.path, self.shape, expected_driver=self.driver, allow_synthetic=True, **kwargs)

    def pool(self):
        entries = []
        for name, fs, fg in (
                ("reference", [1410] * self.shape.gpus, [1410] * self.shape.gpus),
                ("dynamic", [1005] * self.shape.gpus, [1410] * self.shape.gpus),
                ("same_dynamic_alias", [1005] * self.shape.gpus, [1410] * self.shape.gpus)):
            path = self.base / f"{name}.csv"
            path.write_bytes(csv_bytes(rows_for(self.shape, fs, fg)))
            entries.append({"name": name, "path": path.name, "sha256": sha(path)})
        path = self.base / "pool.json"
        path.write_text(json.dumps({"schema_version": 1, "shape": self.shape.__dict__, "driver_identity": self.driver,
                                    "cost_package": {"path": self.path.name, "sha256": sha(self.path)}, "plans": entries}))
        return path


class CostContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="boundary_cost_contract_")
        self.addCleanup(self.temp.cleanup)
        self.fixture = Fixture(self.temp.name)

    def assert_blocked(self):
        with self.assertRaises(Blocked):
            self.fixture.load()

    def test_canonical_raw_recomputation_and_short_warmup(self):
        costs = self.fixture.load()
        self.assertAlmostEqual(costs.operator["gemm", 1005].time_ms, 3)
        self.assertAlmostEqual(costs.operator["spmm", 1005].energy_mj, 20)
        self.assertTrue(costs.synthetic)

    def test_synthetic_requires_explicit_allowance(self):
        with self.assertRaises(Blocked):
            Costs(self.fixture.path, self.fixture.shape, expected_driver=self.fixture.driver)

    def test_wrong_math_or_units_blocks(self):
        for field, value in (("math", {**MATH, "gemm_call": "N,F,F"}),
                             ("units", {"time": "ms", "energy": "J", "power": "W", "clock": "MHz"})):
            with self.subTest(field=field):
                saved = self.fixture.package[field]
                self.fixture.package[field] = value
                self.fixture.refresh()
                self.assert_blocked()
                self.fixture.package[field] = saved
        self.fixture.refresh()

    def test_missing_frequency_or_init_has_no_nominal_fallback(self):
        for kind in ("init", "gemm"):
            with self.subTest(kind=kind):
                saved = self.fixture.operator_rows
                self.fixture.operator_rows = [r for r in saved if not (r["kind"] == kind and r["frequency_mhz"] == 1275)]
                self.fixture.refresh()
                self.assert_blocked()
                self.fixture.operator_rows = saved

    def test_missing_per_gpu_pull_or_switch_direction_blocks(self):
        for component in ("shared_pull", "drain"):
            with self.subTest(component=component):
                saved = self.fixture.aux_rows
                self.fixture.aux_rows = [r for r in saved if not (r["component"] == component and r["gpu"] == 1 and
                    (r["frequency_mhz"] == 1005 if component == "shared_pull" else r["direction"] == "down"))]
                self.fixture.refresh()
                self.assert_blocked()
                self.fixture.aux_rows = saved

    def test_duplicate_iteration_or_changing_operations_blocks(self):
        saved = copy.deepcopy(self.fixture.operator_rows)
        self.fixture.operator_rows[2]["iteration"] = 1
        self.fixture.refresh()
        self.assert_blocked()
        self.fixture.operator_rows = copy.deepcopy(saved)
        self.fixture.operator_rows[2]["operations"] += 1
        self.fixture.refresh()
        self.assert_blocked()

    def test_nonfinite_or_short_operator_window_blocks(self):
        saved = copy.deepcopy(self.fixture.operator_rows)
        for key, value in (("energy_mj", float("nan")), ("wall_ms", 999)):
            self.fixture.operator_rows = copy.deepcopy(saved)
            self.fixture.operator_rows[1][key] = value
            self.fixture.refresh()
            self.assert_blocked()

    def test_missing_unlocked_is_not_assumed_equal_to_fmax(self):
        self.fixture.package["grid_mhz"] = self.fixture.grid[1:]
        self.fixture.refresh()
        self.assert_blocked()

    def test_hidden_legacy_energy_scale_is_not_accepted(self):
        self.fixture.package["energy_scale"] = {"1410": .9}
        self.fixture.refresh()
        self.assert_blocked()

    def test_unsupported_clock_blocks(self):
        self.fixture.package["actual_supported_mhz"] = [1005, 1410]
        self.fixture.refresh()
        self.assert_blocked()

    def test_hardware_or_software_identity_missing_blocks(self):
        self.fixture.environment["hardware"]["gpu_name"] = "SYNTHETIC L40S"
        self.fixture.refresh()
        self.assert_blocked()
        self.fixture.environment["hardware"]["gpu_name"] = "SYNTHETIC A100"
        del self.fixture.environment["hardware"]["cusparse_version"]
        self.fixture.refresh()
        self.assert_blocked()

    def test_auxiliary_control_costs_cannot_inherit_another_driver(self):
        self.fixture.auxiliary_environment["driver_identity"] = {**self.fixture.driver, "binary_sha256": "0" * 64}
        self.fixture.refresh()
        self.assert_blocked()

    def test_archived_idle_requires_explicit_compatibility(self):
        self.fixture.package["idle_provenance"] = {"mode": "compatible_bound_archive", "scope": "all locked work points"}
        self.fixture.refresh()
        self.assert_blocked()
        self.fixture.package["idle_provenance"]["compatibility_assumption"] = "same synthetic power configuration"
        for row in self.fixture.aux_rows:
            if row["component"] == "idle":
                row["warmup"] = 0
        self.fixture.refresh()
        self.fixture.load()

    def test_lag_not_instant_and_diagnostics_must_match(self):
        costs = self.fixture.load()
        option = costs.gpu_option(0, 1005, 1410)
        expected = 1 + 2 * (.2 + 2 * 1 + 4 * 1.5 + 7 * .01) + 3 * (.05 + .01)
        self.assertAlmostEqual(option["time_ms"], expected)
        self.fixture.clock["directions"][0]["lag_upper_ms"] = 0
        self.fixture.refresh()
        self.assert_blocked()

    def test_clock_direction_without_raw_or_matching_workpoint_blocks(self):
        saved = copy.deepcopy(self.fixture.clock)
        self.fixture.clock["directions"][0]["records"] = []
        self.fixture.refresh()
        self.assert_blocked()
        self.fixture.clock = copy.deepcopy(saved)
        self.fixture.clock["directions"][0]["records"][0]["observed_mhz"] = 480
        self.fixture.refresh()
        self.assert_blocked()

    def test_duplicate_clock_trial_identity_blocks(self):
        self.fixture.clock["directions"][0]["records"][1]["iteration"] = 1
        self.fixture.refresh()
        self.assert_blocked()

    def test_raw_or_original_receipt_mutation_blocks(self):
        costs = self.fixture.load()
        self.fixture.files["operator_windows"].write_text("changed")
        with self.assertRaises(Blocked):
            costs.recheck()

    def test_missing_bound_file_after_loading_blocks(self):
        costs = self.fixture.load()
        self.fixture.files["operator_windows"].unlink()
        with self.assertRaises(Blocked):
            costs.recheck()

    def test_boolean_clock_and_numeric_overflow_do_not_produce_draft_scores(self):
        costs = self.fixture.load()
        with self.assertRaises(Blocked):
            costs.score([True] * 4, [True] * 4)
        for row in self.fixture.operator_rows:
            if row["kind"] == "gemm":
                row["energy_mj"] = 1e308
                row["operations"] = 1
        self.fixture.refresh()
        huge = self.fixture.load()
        with self.assertRaises(Blocked):
            huge.score([1410] * 4, [1410] * 4)
        self.fixture.refresh()
        costs = self.fixture.load()
        self.fixture.original.write_text("changed original")
        with self.assertRaises(Blocked):
            costs.recheck()

    def test_exact_static_matches_small_cartesian_enumeration(self):
        costs = self.fixture.load()
        reference = costs.score([1410] * 4, [1410] * 4)
        for slack in (0, .05, .20, .50):
            deadline = reference["time_ms"] * (1 + slack)
            candidates = []
            for vector in product((1005, 1275, 1410), repeat=4):
                score = costs.score(list(vector), list(vector))
                if score["time_ms"] <= deadline:
                    candidates.append((score["energy_mj"], score["time_ms"], list(vector)))
            exact = costs.exact_static(deadline)["choice"]
            self.assertIsNotNone(exact)
            brute = min(candidates)
            self.assertAlmostEqual(exact["score"]["energy_mj"], brute[0])
            self.assertAlmostEqual(exact["score"]["time_ms"], brute[1])

    def test_idle_charged_once_to_global_completion(self):
        costs = self.fixture.load()
        vector = [1005, 1275, 1410, 1410]
        score = costs.score(vector, vector)
        expected = sum(row["energy_mj"] + row["idle_w"] * (score["time_ms"] - row["time_ms"])
                       for row in score["local"])
        self.assertAlmostEqual(score["energy_mj"], expected)
        self.assertEqual(score["switches"], 0)

    def test_common_phase_search_is_bounded_and_retains_no_feasible_choice(self):
        costs = self.fixture.load()
        result = costs.best_common_phase(.001)
        self.assertEqual(result["pairs_evaluated"], 6)
        self.assertIsNone(result["choice"])

    def test_draft_is_synthetic_fresh_and_hash_bound(self):
        pool = self.fixture.pool()
        output = self.fixture.base / "draft"
        document = build_draft(pool, output, allow_synthetic=True)
        self.assertEqual(document["status"], "SYNTHETIC_DRAFT")
        self.assertFalse(document["real_campaign_freeze"])
        self.assertEqual(len(document["roles"]), 4)
        self.assertEqual(len(document["timing_order"]), 5)
        self.assertEqual((output / "draft.sha256").read_text().split()[0], sha(output / "draft.json"))
        self.assertFalse((output / "frozen_predictions.json").exists())
        for role in document["roles"]:
            self.assertIsNone(role["benefit_magnitude_gate"])
            if role["mean_control"]:
                self.assertIn(role["mean_control"], [p["id"] for p in document["physical_plans"]])
        for order in document["timing_order"].values():
            self.assertEqual(len(order), len(set(order)))
            self.assertEqual(set(order), {p["id"] for p in document["physical_plans"]})
        with self.assertRaises(FileExistsError):
            build_draft(pool, output, allow_synthetic=True)

    def test_margin_changes_selection_limit_not_hardware_deadline(self):
        document = build_draft(self.fixture.pool(), self.fixture.base / "draft", allow_synthetic=True)
        for slack in (.05, .10):
            rows = [r for r in document["roles"] if r["slack"] == slack]
            self.assertEqual(rows[0]["predicted_deadline_ms"], rows[1]["predicted_deadline_ms"])
            self.assertGreater(rows[0]["prediction_selection_limit_ms"], rows[1]["prediction_selection_limit_ms"])
            self.assertTrue(rows[0]["static_pick"])
            # All physical static controls survive, regardless of which margin
            # selected them; root empirical comparator must not filter by mu.
            self.assertIn(rows[0]["static_pick"], {p["id"] for p in document["physical_plans"]})

    def test_cheaper_but_late_mean_does_not_disqualify_strict_dynamic(self):
        document = build_draft(self.fixture.pool(), self.fixture.base / "draft", allow_synthetic=True)
        role = next(row for row in document["roles"] if row["slack"] == .05 and row["prediction_margin"] == 0)
        by_id = {row["id"]: row for row in document["physical_plans"]}
        dynamic = by_id[role["dynamic_pick"]]["score"]
        mean = by_id[role["mean_control"]]["score"]
        self.assertLessEqual(dynamic["time_ms"], role["predicted_deadline_ms"])
        self.assertGreater(mean["time_ms"], role["predicted_deadline_ms"])
        self.assertLess(mean["energy_mj"], dynamic["energy_mj"])
        self.assertEqual(role["portfolio_pick"], role["dynamic_pick"])

    def test_feasible_dynamic_loser_is_kept_without_a_gain_gate(self):
        for row in self.fixture.operator_rows:
            if row["kind"] == "spmm" and row["frequency_mhz"] in (1005, 1275):
                row["energy_mj"] *= 3
        self.fixture.refresh()
        document = build_draft(self.fixture.pool(), self.fixture.base / "draft", allow_synthetic=True)
        by_id = {row["id"]: row for row in document["physical_plans"]}
        for role in document["roles"]:
            if role["dynamic_pick"]:
                self.assertIn(role["dynamic_pick"], by_id)
                self.assertEqual(role["portfolio_pick"], role["static_pick"])
                self.assertGreater(by_id[role["dynamic_pick"]]["score"]["energy_mj"],
                                   by_id[role["static_pick"]]["score"]["energy_mj"])

    def test_cost_or_plan_mismatch_stops_before_output_creation(self):
        pool = self.fixture.pool()
        data = json.loads(pool.read_text())
        data["cost_package"]["sha256"] = "0" * 64
        pool.write_text(json.dumps(data))
        output = self.fixture.base / "draft"
        with self.assertRaises(Blocked):
            build_draft(pool, output, allow_synthetic=True)
        self.assertFalse(output.exists())
        pool = self.fixture.pool()
        first = self.fixture.base / "reference.csv"
        first.write_text(first.read_text().replace("spmm", "gemm", 1))
        data = json.loads(pool.read_text())
        data["plans"][0]["sha256"] = sha(first)
        pool.write_text(json.dumps(data))
        with self.assertRaises(Blocked):
            build_draft(pool, output, allow_synthetic=True)
        self.assertFalse(output.exists())

    def test_duplicate_source_names_or_partial_unlocked_blocks(self):
        pool = self.fixture.pool()
        data = json.loads(pool.read_text())
        data["plans"][1]["name"] = data["plans"][0]["name"]
        pool.write_text(json.dumps(data))
        with self.assertRaises(Blocked):
            build_draft(pool, self.fixture.base / "draft", allow_synthetic=True)
        path = self.fixture.base / "partial.csv"
        path.write_bytes(csv_bytes(rows_for(self.fixture.shape, [0, 1410, 1410, 1410], [0, 1410, 1410, 1410])))
        with self.assertRaises(Blocked):
            read_candidate(path, self.fixture.shape, self.fixture.grid)


if __name__ == "__main__":
    unittest.main()
