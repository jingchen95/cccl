#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU-only repair tests; real L40S files are read, synthetic copies may be altered."""
import copy
import csv
import importlib.util
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


REPAIR = Path(__file__).resolve().parent.parent
SPIKES = REPAIR.parent
ORIGINAL = SPIKES / "blackwell_cholesky_20261112_v2_cpu"
REAL = SPIKES / "cholesky_l40s_chain_20261102/results/chain_281794"
sys.path.insert(0, str(ORIGINAL / "tools"))
sys.path.insert(0, str(REPAIR / "tools"))
import campaign  # noqa: E402


def load_repaired(name):
    # Original helper modules prepend their own tools path while importing.
    # Load the two proposed files explicitly so path changes cannot test v2 by accident.
    spec = importlib.util.spec_from_file_location(name, REPAIR / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


calibrate_chol = load_repaired("calibrate_chol")
freeze_chol = load_repaired("freeze_chol")


def rows(path):
    with Path(path).open() as file:
        return list(csv.DictReader(file))


def write_rows(path, records):
    with Path(path).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


class CalibrationMappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory(prefix="bw-v2-proposed-calibration-")
        cls.base = Path(cls.scratch.name) / "base"
        step = cls.base / "step1b"
        run = step / "runs" / campaign.CALIBRATION_PLAN
        (step / "plans").mkdir(parents=True)
        cls.plan = ORIGINAL / "plans/plans_blackwell_heft1/heft1_k2_fmax.csv"
        shutil.copy2(cls.plan, step / "plans" / cls.plan.name)
        fake = ORIGINAL / "tests/fake_planned_cholesky.py"
        command = [sys.executable, "-B", str(fake), "--plan", str(cls.plan), "--results-dir", str(run),
                   "--tile-size", "4096", "--ntiles", "16", "--factorization", "cholesky", "--inline-capture", "1",
                   "--publish", "none", "--transport", "staged", "--switch-mode", "drain", "--warmup", "1",
                   "--repetitions", "2", "--energy-batch-repetitions", "1"]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        cls.binary, cls.runner = campaign.sha(fake), "a" * 64
        tokens = dict(campaign.ENV_TOKENS, repetitions="2", verify="")
        (step / "environment.txt").write_text(
            f"binary_sha256={cls.binary}\nrunner_sha256={cls.runner}\nsynthetic=1\nplan_dir="
            + " ".join(f"{key}={value}" for key, value in tokens.items()) + "\n"
        )
        (step / "run_log.csv").write_text(f"plan,exit_code\n{campaign.CALIBRATION_PLAN},0\n")
        cls.platform = campaign.platform()

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def setUp(self):
        self.case = tempfile.TemporaryDirectory(prefix="bw-v2-proposed-calibration-case-")
        root = Path(self.case.name) / "case"
        shutil.copytree(self.base, root)
        self.run = root / "step1b/runs" / campaign.CALIBRATION_PLAN

    def tearDown(self):
        self.case.cleanup()

    def compute(self):
        return calibrate_chol.compute(self.run, self.plan, self.binary, self.runner, self.platform, True)

    def structure(self):
        return rows(self.plan), rows(self.run / "logical_tasks.csv"), rows(self.run / "task_regions.csv")

    def test_valid_synthetic_calibration_still_accepted(self):
        document, problems = self.compute()
        self.assertEqual(problems, [])
        self.assertTrue(document["status"].startswith("SYNTHETIC"))
        for entry in document["kinds"].values():
            self.assertAlmostEqual(entry["factor"], 1.01, places=6)

    def test_swapped_potrf_gemm_regions_stop_before_kind_attribution(self):
        plan_rows = rows(self.plan)
        pots = [int(r["task_id"]) for r in plan_rows if r["symbol"].startswith("POTRF_")]
        gems = [int(r["task_id"]) for r in plan_rows if r["symbol"].startswith("GEMM_")]
        permutation = {}
        for left, right in zip(pots, gems):
            permutation[left], permutation[right] = right, left
        mapping = rows(self.run / "task_regions.csv")
        for record in mapping:
            record["task_id"] = str(permutation.get(int(record["task_id"]), int(record["task_id"])))
        write_rows(self.run / "task_regions.csv", mapping)
        document, problems = self.compute()
        self.assertIsNone(document)
        self.assertTrue(any("mapping differs" in p for p in problems), problems)

    def test_changed_logical_symbol_stops(self):
        logical = rows(self.run / "logical_tasks.csv")
        logical[0]["symbol"] = "GEMM_FALSE_LABEL"
        write_rows(self.run / "logical_tasks.csv", logical)
        document, problems = self.compute()
        self.assertIsNone(document)
        self.assertTrue(any("symbols differ" in p for p in problems), problems)

    def test_duplicate_missing_foreign_ids_stop_in_both_structure_files(self):
        baseline = self.structure()
        for index in (1, 2):
            for fault in ("duplicate", "missing", "foreign"):
                with self.subTest(file=index, fault=fault):
                    candidate = copy.deepcopy(baseline)
                    if fault == "duplicate":
                        candidate[index].append(dict(candidate[index][0]))
                    elif fault == "missing":
                        candidate[index].pop()
                    else:
                        candidate[index][0]["task_id"] = str(campaign.TASKS + 7)
                    problems = calibrate_chol.check_singleton_mapping(*candidate)
                    self.assertTrue(any("task coverage" in p for p in problems), problems)

    def test_duplicate_plan_task_or_shared_region_is_not_singleton_plan(self):
        baseline = self.structure()
        for field in ("task_id", "region_id"):
            with self.subTest(field=field):
                candidate = copy.deepcopy(baseline)
                candidate[0][0][field] = candidate[0][1][field]
                self.assertTrue(calibrate_chol.check_singleton_mapping(*candidate))

    def test_real_l40s_singleton_map_accepted_read_only(self):
        step = REAL / "step1b_calibration"
        run = step / "runs/heft1_k4_fmax"
        problems = calibrate_chol.check_singleton_mapping(
            rows(step / "plans/heft1_k4_fmax.csv"), rows(run / "logical_tasks.csv"), rows(run / "task_regions.csv")
        )
        self.assertEqual(problems, [])


class VerificationBoundTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix="bw-v2-proposed-threshold-")
        self.run = Path(self.scratch.name)

    def tearDown(self):
        self.scratch.cleanup()

    def check(self, threshold, backward_error):
        for iteration in range(3):
            (self.run / f"verification_{iteration}.txt").write_text(
                "status=PASS\ndiagonal_ok=true\nskipped_tasks=0\npositions=1056\n"
                f"threshold={threshold}\nbackward_error={backward_error}\nsampled_scaled_residual=1e-19\n"
            )
        problems = []
        freeze_chol.check_verification("proposed-threshold-test", self.run, problems)
        return problems

    def test_valid_formula_and_serialized_real_bound_accepted(self):
        self.assertEqual(self.check("7.2760686365388296e-12", "1.0957864151021984e-15"), [])

    def test_reported_large_bound_cannot_authorize_backward_error_one(self):
        problems = self.check("2", "1")
        self.assertTrue(problems)
        self.assertTrue(all("expected gamma_(N+1)" in p for p in problems))

    def test_wrong_positive_threshold_rejected_even_for_tiny_residual(self):
        self.assertTrue(self.check("1e-8", "1e-15"))

    def test_roundoff_serialization_variation_does_not_relax_residual_bound(self):
        bound = freeze_chol.expected_cholesky_threshold()
        one_ulp_larger = math.nextafter(bound, math.inf)
        self.assertEqual(self.check(repr(one_ulp_larger), "1e-15"), [])
        self.assertTrue(self.check(repr(one_ulp_larger), repr(one_ulp_larger)))

    def test_nonfinite_negative_or_zero_thresholds_rejected(self):
        for threshold in ("nan", "inf", "0", "-1"):
            with self.subTest(threshold=threshold):
                self.assertTrue(self.check(threshold, "1e-15"))

    def test_real_l40s_verification_records_accepted_read_only(self):
        problems = []
        freeze_chol.check_verification("real-L40S", REAL / "materialize/heft/runs/heft_k4_fmax", problems)
        self.assertEqual(problems, [])


class VerificationHelpersTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory(prefix="bw-v2-proposed-helper-")
        self.run = Path(self.scratch.name)
        real_run = REAL / "materialize/heft/runs/heft_k4_fmax"
        for name in ("logical_tasks.csv", "task_regions.csv", "region_handles.csv"):
            shutil.copy2(real_run / name, self.run / name)
        self.plan = REAL / "materialize/heft/plans/heft_k4_fmax.csv"

    def tearDown(self):
        self.scratch.cleanup()

    def append_helper(self, symbol):
        logical = rows(self.run / "logical_tasks.csv")
        mapping = rows(self.run / "task_regions.csv")
        helper = dict(logical[0], task_id="999999", symbol=symbol)
        logical.append(helper)
        mapping.append({"task_id": "999999", "region_id": mapping[0]["region_id"]})
        write_rows(self.run / "logical_tasks.csv", logical)
        write_rows(self.run / "task_regions.csv", mapping)

    def test_real_136_copyout_helpers_accepted(self):
        logical = rows(self.run / "logical_tasks.csv")
        self.assertEqual(sum(row["symbol"].startswith("VERIFY_COPYOUT_") for row in logical), 136)
        fingerprint, extras = freeze_chol.executor_map_fingerprint(self.run, self.plan)
        self.assertEqual(extras, [])
        self.assertEqual(fingerprint, campaign.cut_fingerprint(self.plan))

    def test_exact_peer_probe_helper_accepted(self):
        self.append_helper("VERIFY_PEER_PROBE_A00")
        fingerprint, extras = freeze_chol.executor_map_fingerprint(self.run, self.plan)
        self.assertEqual(extras, [])
        self.assertEqual(fingerprint, campaign.cut_fingerprint(self.plan))

    def test_unknown_verify_prefix_task_reported_as_extra(self):
        self.append_helper("VERIFY_UNEXPECTED_COMPUTE")
        _, extras = freeze_chol.executor_map_fingerprint(self.run, self.plan)
        self.assertEqual(extras, ["VERIFY_UNEXPECTED_COMPUTE"])

    def test_nearly_named_peer_probe_is_not_accepted(self):
        self.append_helper("VERIFY_PEER_PROBE_A01")
        _, extras = freeze_chol.executor_map_fingerprint(self.run, self.plan)
        self.assertEqual(extras, ["VERIFY_PEER_PROBE_A01"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
