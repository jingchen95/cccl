# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU counterexamples for separated search, charged restarts, and durable comparison resumption."""

import copy
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bounded_static_comparison
import compare_static_joint
import joint_search
from comparison_checkpoint import ComparisonCheckpoint, atomic_json
from model import DAG, Task
from test_joint_search import small_context


class BoundedComparisonTest(unittest.TestCase):
    def test_result_publication_cannot_overwrite_an_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            atomic_json(path, {"original": True}, overwrite=False)
            with self.assertRaises(FileExistsError):
                atomic_json(path, {"replacement": True}, overwrite=False)
            self.assertEqual(json.loads(path.read_text()), {"original": True})

    def setUp(self):
        self.ctx = small_context()
        self.ctx["dag"] = DAG([Task(index, "X", (), 0) for index in range(3)])
        self.ctx["ids"] = [0, 1, 2]
        self.assignments = {"heft": (0, 0, 1), "own": (0, 1, 1)}
        self.fast = (1, 1, 0)
        self.efficient = (1, 0, 1)
        self.log = []

    def simulate(self, plan, dag, platform):
        region_of = plan.region_of()
        assignment = tuple(plan.regions[region_of[task]].gpu for task in self.ctx["ids"])
        mhz = {region.gpu: region.mhz for region in plan.regions}
        clocks = tuple(mhz.get(gpu, 2000) for gpu in range(2))
        self.log.append((assignment, clocks))
        if assignment == self.fast:
            # The fastest placement at max clock has poor energy and cannot lower a clock within the deadline.
            outcome = (4.0, 120.0) if clocks == (2000, 2000) else (8.0, 90.0)
        elif assignment == self.efficient:
            outcome = (6.0, 30.0) if clocks == (1000, 2000) else (5.5, 95.0)
        else:
            outcomes = {
                self.assignments["heft"]: {(2000, 2000): (5.0, 100.0), (1000, 2000): (6.0, 70.0),
                                           (2000, 1000): (6.0, 80.0), (1000, 1000): (8.0, 60.0)},
                self.assignments["own"]: {(2000, 2000): (6.0, 90.0), (1000, 2000): (7.0, 60.0),
                                          (2000, 1000): (6.0, 50.0), (1000, 1000): (8.0, 40.0)},
            }
            outcome = outcomes.get(assignment, {}).get(clocks, (9.0, 100.0))
        return SimpleNamespace(time_ms=outcome[0], energy_mj=outcome[1])

    def compare(self, **kwargs):
        arguments = {"ctx": self.ctx, "priority": [0, 1, 2], "cuts": ["single"], "slacks": [20], "seeds": [0],
                     "joint_budget": 16, "max_static_vectors": 4, "assignments": self.assignments,
                     "restarts": 2, "sequential_refinement": True}
        arguments.update(kwargs)
        with patch.object(joint_search, "simulate", side_effect=self.simulate):
            return compare_static_joint.compare(**arguments)

    def test_clock_mapping_coupling_and_sequential_stage_separation(self):
        proposals = itertools.cycle([(self.fast, (1, 1)), (self.efficient, (0, 1))])
        calls_by_stage = {}
        original_run = ComparisonCheckpoint.run

        def stage(store, name, operation):
            begin = len(self.log)
            result = original_run(store, name, operation)
            calls_by_stage[name] = self.log[begin:]
            return result

        with patch.object(joint_search, "neighbour", side_effect=lambda *args: next(proposals)):
            with patch.object(ComparisonCheckpoint, "run", stage):
                result = self.compare()
        row = result["results"][0]
        self.assertEqual(row["B_portfolio"]["energy_mj"], 50.0)
        sequential, joint = row["S_sequential_refined"][0], row["C_joint"][0]
        self.assertEqual(joint["selected"]["energy_mj"], 30.0)
        self.assertTrue(joint["improved_over_B"])
        self.assertTrue(joint["novel_mapping_feasible"])
        self.assertEqual(sequential["selected"]["energy_mj"], 50.0)
        self.assertTrue(sequential["returned_via_B_fallback"])
        self.assertEqual(sequential["cuts"][0]["frozen_mapping"], list(self.fast))
        for name, evaluations in calls_by_stage.items():
            if name.startswith("S_") and "restart" in name:
                self.assertTrue(all(clocks == (2000, 2000) for assignment, clocks in evaluations))
            if name.endswith("frozen-mapping-clocks"):
                self.assertEqual({assignment for assignment, clocks in evaluations}, {self.fast})
                self.assertEqual({clocks for assignment, clocks in evaluations},
                                 {(1000, 1000), (1000, 2000), (2000, 1000), (2000, 2000)})

    def test_total_budget_is_split_not_multiplied_by_restarts(self):
        result = self.compare(cuts=["merged", "single"], seeds=[0, 1], restarts=4, joint_budget=32)
        row = result["results"][0]
        used = result["static_optimisation"]["used_calls"]
        for method in ("C_joint", "S_sequential_refined"):
            for seed in row[method]:
                self.assertLessEqual(seed["used_calls"], 32)
                self.assertEqual(sum(cut["allocated_calls"] for cut in seed["cuts"]), 32)
                self.assertLessEqual(seed["selected"]["energy_mj"], row["B_portfolio"]["energy_mj"])
                used += seed["used_calls"]
                for cut in seed["cuts"]:
                    self.assertLessEqual(cut["used_calls"], cut["allocated_calls"])
                    self.assertEqual(len(cut["restarts"]), 4)
                    if method.startswith("S"):
                        self.assertEqual(cut["clock_calls"], 4)
                        self.assertEqual(sum(r["allocated_calls"] for r in cut["restarts"]) + cut["reserved_clock_calls"], 16)
        self.assertEqual(used, len(self.log))
        self.assertEqual(result["accounting"]["completed_simulator_calls"], used)

    def test_raw_discovery_does_not_inherit_B_feasibility(self):
        with patch.object(joint_search, "search", return_value=(None, 0)):
            result = self.compare(sequential_refinement=False)
        row = result["results"][0]
        selected = row["C_joint"][0]
        self.assertTrue(selected["returned_via_B_fallback"])
        self.assertFalse(selected["raw_feasible_found"])
        self.assertFalse(selected["novel_mapping_feasible"])
        self.assertFalse(selected["improved_over_B"])
        self.assertEqual(row["seed_summary"]["C_joint"]["raw_feasible_discovery_count"], 0)

    def test_insufficient_sequential_reservation_is_rejected_before_scoring(self):
        with self.assertRaisesRegex(ValueError, "clock calls"):
            self.compare(joint_budget=7)
        self.assertEqual(self.log, [])

    def test_resume_replays_unfinished_stage_without_repeating_completed_scores(self):
        clean = self.compare(joint_budget=12)
        clean_calls = len(self.log)
        self.log.clear()
        original_run = ComparisonCheckpoint.run
        interrupted = False

        def interrupt(store, name, operation):
            def wrapped(evaluate):
                def score(assignment, clocks, compute):
                    nonlocal interrupted
                    result = evaluate(assignment, clocks, compute)
                    if name.startswith("C_joint") and not interrupted:
                        interrupted = True
                        raise KeyboardInterrupt("after a score was durably committed")
                    return result
                return operation(score)
            return original_run(store, name, wrapped)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "run"
            with patch.object(ComparisonCheckpoint, "run", interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.compare(joint_budget=12, checkpoint_dir=checkpoint)
            resumed = self.compare(joint_budget=12, checkpoint_dir=checkpoint, resume=True)
            def scientific(value):
                if isinstance(value, dict):
                    return {key: scientific(item) for key, item in value.items()
                            if key not in ("elapsed_s", "simulation_s", "elapsed_s_this_process",
                                           "new_simulator_calls_this_process")}
                if isinstance(value, list):
                    return [scientific(item) for item in value]
                return value
            self.assertEqual(scientific(resumed["results"]), scientific(clean["results"]))
            self.assertEqual(len(self.log), clean_calls)
            self.assertEqual(resumed["accounting"]["completed_simulator_calls"], clean_calls)
            self.assertGreater(resumed["accounting"]["journal_hits_this_process"], 0)
            self.assertTrue(any(not attempt["completed"] for attempt in resumed["accounting"]["attempts"]))

    def test_resume_rejects_protocol_or_model_changes_and_nonresume_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "run"
            self.compare(checkpoint_dir=checkpoint, joint_budget=12)
            before = len(self.log)
            with self.assertRaisesRegex(ValueError, "already contains"):
                self.compare(checkpoint_dir=checkpoint, joint_budget=12)
            with self.assertRaisesRegex(ValueError, "identity differs"):
                self.compare(checkpoint_dir=checkpoint, resume=True, joint_budget=14)
            self.ctx["p"].curves["X"].points[1000] = (3.0, 5.0)
            with self.assertRaisesRegex(ValueError, "identity differs"):
                self.compare(checkpoint_dir=checkpoint, resume=True, joint_budget=12)
            self.assertEqual(len(self.log), before)

    def test_identity_change_during_run_rejects_and_poisoned_checkpoint_cannot_resume(self):
        original_identity = bounded_static_comparison.comparison_identity
        calls = 0

        def changing_identity(ctx):
            nonlocal calls
            calls += 1
            identity = original_identity(ctx)
            if calls > 3:
                identity = copy.deepcopy(identity)
                identity["changed_source"] = True
            return identity

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "run"
            with patch.object(bounded_static_comparison, "comparison_identity", side_effect=changing_identity):
                with self.assertRaisesRegex(ValueError, "changed during"):
                    self.compare(checkpoint_dir=checkpoint, joint_budget=12)
            self.assertTrue(json.loads((checkpoint / "checkpoint.json").read_text())["identity_invalid"])
            with self.assertRaisesRegex(ValueError, "identity differs"):
                self.compare(checkpoint_dir=checkpoint, resume=True, joint_budget=12)


if __name__ == "__main__":
    unittest.main()
