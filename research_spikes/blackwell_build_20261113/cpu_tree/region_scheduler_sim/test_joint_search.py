# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU regressions for refinement budgets, feasible candidates, and candidate provenance.

Run with: python3 -m unittest discover -s research_spikes/region_scheduler_sim -p test_joint_search.py
"""

import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import joint_search
from model import Curve, DAG, Platform, Task, Transfer


def small_context():
    platform = Platform(
        "synthetic", (1000, 2000), 5.0, 10.0, 0.0, 0.0, 0.0, 0.0,
        Transfer(0.0, 100.0, 0.0),
        curves={"X": Curve("X", {1000: (2.0, 5.0), 2000: (1.0, 8.0)})},
        fine_step=1000,
    )
    dag = DAG([Task(0, "X", (), 0), Task(1, "X", (), 0)])
    return {"p": platform, "dag": dag, "k": 2, "ids": [0, 1], "levels": [1000, 2000]}


class EvaluatorBudgetTest(unittest.TestCase):
    def test_fixed_clock_mapping_move_is_kept_at_the_frequency_boundary(self):
        rng = SimpleNamespace(random=lambda: 0.7, randrange=lambda n: 0, choice=lambda choices: choices[-1])
        args = ((0, 0), (1, 1), rng, 2, 2, lambda assignment, task: None)
        self.assertIsNone(joint_search.neighbour(*args))  # joint move requests an unsupported clock above fmax
        self.assertEqual(joint_search.neighbour(*args, fixed_clocks=(1, 1)), ((1, 0), (1, 1)))

    def test_cached_result_remains_available_at_budget(self):
        ctx = small_context()
        evaluator = joint_search.Evaluator(ctx["dag"], ctx["p"], 2, ctx["ids"], ctx["levels"], "single", budget=1)
        with patch.object(joint_search, "simulate", wraps=joint_search.simulate) as simulate:
            result = evaluator((0, 0), (1, 1))
            self.assertEqual(evaluator((0, 0), (1, 1)), result)
            with self.assertRaises(joint_search.EvaluationBudgetExceeded):
                evaluator((0, 1), (1, 1))
        self.assertEqual(evaluator.calls, 1)
        self.assertEqual(simulate.call_count, 1)

    def test_sample_batch_cannot_exceed_remaining_budget(self):
        ctx = small_context()
        starts = [("seq", (0, 0), (1, 1))]
        for budget in (1, 2, 10):
            with self.subTest(budget=budget):
                with patch.object(joint_search, "make_starts", return_value=starts):
                    with patch.object(joint_search, "simulate", wraps=joint_search.simulate) as simulate:
                        best, calls = joint_search.search(
                            ctx, "single", 100.0, budget, random.Random(1), ("seq",), sample=32,
                        )
                self.assertIsNotNone(best)
                self.assertLessEqual(calls, budget)
                self.assertEqual(simulate.call_count, calls)

    def test_zero_budget_does_not_construct_starts(self):
        with patch.object(joint_search, "make_starts") as make_starts:
            self.assertEqual(joint_search.search(small_context(), "single", 10.0, 0, random.Random(1), ("seq",)), (None, 0))
        make_starts.assert_not_called()

    def test_start_evaluation_also_respects_budget(self):
        starts = [("seq", (0, 0), (1, 1)), ("own", (0, 1), (1, 1)), ("chain", (1, 0), (1, 1))]
        with patch.object(joint_search, "make_starts", return_value=starts):
            with patch.object(joint_search, "simulate", wraps=joint_search.simulate) as simulate:
                best, calls = joint_search.search(small_context(), "single", 100.0, 2, random.Random(1), ("seq",))
        self.assertIsNotNone(best)
        self.assertEqual(calls, 2)
        self.assertEqual(simulate.call_count, 2)

    def test_explicit_starts_bypass_historical_seed_construction(self):
        starts = [("own", (0, 1), (1, 1))]
        with patch.object(joint_search, "make_starts") as make_starts:
            best, calls = joint_search.search(
                small_context(), "single", 100.0, 1, random.Random(1), (), initial_starts=starts,
            )
        make_starts.assert_not_called()
        self.assertEqual(calls, 1)
        self.assertEqual(best[2:4], ((0, 1), (1, 1)))

    def test_explicit_empty_starts_do_not_fall_back_to_historical_seeds(self):
        with patch.object(joint_search, "make_starts") as make_starts:
            result = joint_search.search(small_context(), "single", 100.0, 2, random.Random(1), (), initial_starts=[])
        make_starts.assert_not_called()
        self.assertEqual(result, (None, 0))


class FeasibleNeighbourTest(unittest.TestCase):
    def run_sample(self, first_result):
        ctx = small_context()
        starts = [("seq", (0, 0), (1, 1))]
        first, second = ((1, 0), (1, 1)), ((0, 1), (1, 1))
        outcomes = {(0, 0): (10.0, 100.0), first[0]: first_result, second[0]: (10.0, 90.0)}

        def simulate(plan, dag, platform):
            region_of = plan.region_of()
            assignment = tuple(plan.regions[region_of[t]].gpu for t in ctx["ids"])
            time_ms, energy_mj = outcomes[assignment]
            return SimpleNamespace(time_ms=time_ms, energy_mj=energy_mj)

        archive, trace = {}, []
        with patch.object(joint_search, "make_starts", return_value=starts):
            with patch.object(joint_search, "simulate", side_effect=simulate):
                with patch.object(joint_search, "neighbour", side_effect=[first, second]):
                    best, calls = joint_search.search(
                        ctx, "single", 10.0, 3, random.Random(1), ("seq",),
                        sample=2, trace=trace, archive=archive,
                    )
        self.assertEqual(calls, 3)
        return best, archive, trace

    def test_lower_penalty_infeasible_candidate_does_not_hide_feasible_improvement(self):
        # The infeasible neighbour scores 3, below the feasible neighbour's 90. Choosing only the best penalised
        # neighbour previously discarded the feasible improvement, incorrectly returning the initial energy of 100.
        best, archive, trace = self.run_sample((11.0, 1.0))
        self.assertEqual(best[0], 90.0)
        self.assertEqual(best[2], (0, 1))
        self.assertIn(((0, 1), (1, 1)), archive)
        self.assertNotIn(((1, 0), (1, 1)), archive)
        self.assertEqual(trace, [(1, 100.0), (3, 90.0)])

    def test_all_evaluated_feasible_neighbours_are_archived(self):
        best, archive, trace = self.run_sample((10.0, 80.0))
        self.assertEqual(best[0], 80.0)
        self.assertIn(((1, 0), (1, 1)), archive)
        self.assertIn(((0, 1), (1, 1)), archive)
        self.assertEqual(trace, [(1, 100.0), (2, 80.0)])

    def test_time_objective_freezes_clocks_and_can_choose_a_higher_energy_mapping(self):
        ctx = small_context()
        measured_clocks = []

        def simulate(plan, dag, platform):
            measured_clocks.extend(region.mhz for region in plan.regions)
            first_gpu = plan.regions[plan.region_of()[0]].gpu
            return SimpleNamespace(time_ms=4.0 if first_gpu else 5.0, energy_mj=100.0 if first_gpu else 1.0)

        with patch.object(joint_search, "simulate", side_effect=simulate):
            with patch.object(joint_search, "neighbour", return_value=((1, 0), (0, 1))):
                best, calls = joint_search.search(
                    ctx, "single", float("inf"), 2, random.Random(1), (),
                    initial_starts=[("seq", (0, 0), (1, 1))], objective="time", fixed_clocks=(1, 1), sample=1,
                )
        self.assertEqual(best[:4], (100.0, 4.0, (1, 0), (1, 1)))
        self.assertEqual(calls, 2)
        self.assertEqual(set(measured_clocks), {2000})


class CandidateProvenanceTest(unittest.TestCase):
    def test_actual_priority_grid_and_model_identity_are_saved(self):
        ctx = small_context()
        archive = {((0, 1), (1, 0)): (10.0, 2.0, "seq")}
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(save_dir=directory, platform="synthetic", input="two_tasks", k=2)
            count = joint_search.save_candidates(args, ctx, 5, "single", 0, archive, prio=[1, 0])
            artifact = Path(directory) / "synthetic_two_tasks_k2_s5_single_seed0.json"
            saved = json.loads(artifact.read_text())
            self.assertEqual(count, 1)
            self.assertEqual(saved["priority"], [1, 0])
            self.assertEqual(saved["task_ids"], [0, 1])
            self.assertEqual(saved["clock_levels_mhz"], [1000, 2000])
            self.assertEqual(saved["candidates"][0]["clocks_mhz"], [2000, 1000])
            self.assertIn("seed construction", saved["budget_scope"])
            identity = saved["model_identity"]
            self.assertEqual(len(identity["platform_sha256"]), 64)
            self.assertEqual(len(identity["dag_sha256"]), 64)
            self.assertEqual(len(identity["source_sha256"]["simulator.py"]), 64)
            ctx["p"].curves["X"].points[1000] = (3.0, 5.0)
            joint_search.save_candidates(args, ctx, 5, "single", 0, archive, prio=[1, 0])
            changed = json.loads(artifact.read_text())
            self.assertNotEqual(changed["model_identity"]["platform_sha256"], identity["platform_sha256"])
            ctx["dag"].initial_bytes[0] = 64
            joint_search.save_candidates(args, ctx, 5, "single", 0, archive, prio=[1, 0])
            changed = json.loads(artifact.read_text())
            self.assertNotEqual(changed["model_identity"]["dag_sha256"], identity["dag_sha256"])


if __name__ == "__main__":
    unittest.main()
