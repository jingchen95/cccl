# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU tests of fair static-clock enumeration and the nested A/B/C comparison."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import compare_static_joint
import joint_search
import model
from model import DAG, Task
from test_joint_search import small_context


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.ctx = small_context()
        self.ctx["dag"] = DAG([Task(index, "X", (), 0) for index in range(3)])
        self.ctx["ids"] = [0, 1, 2]
        self.assignments = {"heft": (0, 0, 1), "own": (0, 1, 1)}
        self.evaluated = []

    def simulate(self, plan, dag, platform):
        region_of = plan.region_of()
        assignment = tuple(plan.regions[region_of[task]].gpu for task in self.ctx["ids"])
        mhz = {region.gpu: region.mhz for region in plan.regions}
        clocks = tuple(mhz.get(gpu, 2000) for gpu in range(2))
        self.evaluated.append((assignment, clocks))
        # The max-clock winner is HEFT, but the owner structure has a better feasible static-clock optimum.
        outcomes = {
            self.assignments["heft"]: {(2000, 2000): (5.0, 100.0), (1000, 2000): (6.0, 70.0),
                                       (2000, 1000): (6.0, 80.0), (1000, 1000): (8.0, 60.0)},
            self.assignments["own"]: {(2000, 2000): (6.0, 90.0), (1000, 2000): (7.0, 60.0),
                                      (2000, 1000): (6.0, 50.0), (1000, 1000): (8.0, 40.0)},
        }
        time_ms, energy_mj = outcomes.get(assignment, {}).get(clocks, (9.0, 100.0))
        return SimpleNamespace(time_ms=time_ms, energy_mj=energy_mj)

    def compare(self, **kwargs):
        arguments = {"ctx": self.ctx, "priority": [0, 1, 2], "cuts": ["merged"], "slacks": [20],
                     "seeds": [0], "joint_budget": 0, "max_static_vectors": 4, "assignments": self.assignments}
        arguments.update(kwargs)
        with patch.object(joint_search, "simulate", side_effect=self.simulate):
            return compare_static_joint.compare(**arguments)

    def test_A_and_B_use_the_same_exhaustive_fixed_mapping_clock_solver(self):
        result = self.compare()
        row = result["results"][0]
        self.assertEqual(row["deadline_ms"], 6.0)
        self.assertEqual(row["A_sequential"]["family"], "heft")
        self.assertEqual(row["A_sequential"]["clocks_mhz"], [1000, 2000])
        self.assertEqual(row["A_sequential"]["energy_mj"], 70.0)
        self.assertEqual(row["B_portfolio"]["family"], "own")
        self.assertEqual(row["B_portfolio"]["clocks_mhz"], [2000, 1000])
        self.assertEqual(row["B_portfolio"]["energy_mj"], 50.0)
        for assignment in self.assignments.values():
            self.assertEqual({clocks for mapping, clocks in self.evaluated if mapping == assignment},
                             {(1000, 1000), (1000, 2000), (2000, 1000), (2000, 2000)})
        # Max-clock results are cache hits during enumeration, so only 2 structures x 4 vectors are simulated.
        self.assertEqual(result["static_optimisation"]["used_calls"], 8)

    def test_C_retains_B_incumbent_with_zero_or_small_budget(self):
        for budget in (0, 9):
            with self.subTest(budget=budget):
                result = self.compare(cuts=["merged", "single"], joint_budget=budget, seeds=[0, 1])
                self.assertEqual(sum(result["refinement"]["allocation_by_cut"].values()), budget)
                row = result["results"][0]
                for refined in row["C_joint"]:
                    self.assertLessEqual(refined["selected"]["energy_mj"], row["B_portfolio"]["energy_mj"])
                    self.assertLessEqual(refined["used_calls"], budget)
                    for cut in refined["cuts"]:
                        self.assertLessEqual(cut["used_calls"], cut["allocated_calls"])
                        self.assertEqual(cut["initial_starts"], 2)
                        self.assertEqual(cut["start_feasible_count"], 2)
                        self.assertEqual(cut["start_infeasible_count"], 0)

    def test_infeasible_portfolio_does_not_prevent_mapping_refinement(self):
        # Both structured mappings are late at every clock. Moving task 0 of the HEFT mapping to GPU 1 creates a
        # feasible plan; the driver must not suppress that search just because B has no feasible incumbent.
        moved_assignment = (1, 0, 1)

        def simulate(plan, dag, platform):
            region_of = plan.region_of()
            assignment = tuple(plan.regions[region_of[task]].gpu for task in self.ctx["ids"])
            if assignment == moved_assignment:
                return SimpleNamespace(time_ms=4.0, energy_mj=55.0)
            return self.simulate(plan, dag, platform)

        with patch.object(joint_search, "simulate", side_effect=simulate):
            with patch.object(joint_search, "make_starts") as make_starts:
                with patch.object(joint_search, "neighbour", return_value=(moved_assignment, (1, 1))):
                    with patch.object(joint_search, "search", wraps=joint_search.search) as search:
                        result = compare_static_joint.compare(
                            self.ctx, [0, 1, 2], ["merged"], [0], [0], 3, 4,
                            ref_ms=4.0, assignments=self.assignments,
                        )
        make_starts.assert_not_called()
        row = result["results"][0]
        self.assertIsNone(row["A_sequential"])
        self.assertIsNone(row["B_portfolio"])
        refined = row["C_joint"][0]
        self.assertEqual(refined["selected"]["assignment"], list(moved_assignment))
        self.assertEqual(refined["selected"]["time_ms"], 4.0)
        self.assertEqual(refined["selected"]["energy_mj"], 55.0)
        self.assertEqual(refined["used_calls"], 3)
        self.assertEqual(refined["cuts"][0]["start_feasible_count"], 0)
        self.assertEqual(refined["cuts"][0]["start_infeasible_count"], 2)
        self.assertIsNone(refined["cuts"][0]["skip_reason"])
        starts = {name: (assignment, clocks) for name, assignment, clocks in search.call_args.kwargs["initial_starts"]}
        self.assertEqual(starts["seq"], (self.assignments["heft"], (1, 1)))
        self.assertEqual(starts["own"], (self.assignments["own"], (1, 0)))

    def test_mixed_feasible_and_infeasible_families_have_explicit_start_counts(self):
        result = self.compare(ref_ms=5.5, slacks=[0], joint_budget=0)
        cut = result["results"][0]["C_joint"][0]["cuts"][0]
        self.assertEqual(cut["initial_starts"], 2)
        self.assertEqual(cut["start_feasible_count"], 1)
        self.assertEqual(cut["start_infeasible_count"], 1)

    def test_C_does_not_replace_B_with_a_worse_refinement_result(self):
        worse = (80.0, 6.0, self.assignments["heft"], (1, 0), "seq")
        with patch.object(joint_search, "search", return_value=(worse, 1)):
            result = self.compare(joint_budget=1)
        row = result["results"][0]
        self.assertEqual(row["C_joint"][0]["selected"]["energy_mj"], 50.0)

    def test_explicit_reference_priority_and_space_are_shared_and_recorded(self):
        with patch.object(joint_search, "make_starts") as make_starts:
            result = self.compare(priority=[2, 0, 1], cuts=["single", "merged"], joint_budget=4, ref_ms=6.0, slacks=[0, 20])
        make_starts.assert_not_called()
        fixed = result["fixed_space"]
        self.assertEqual(fixed["priority"], [2, 0, 1])
        self.assertEqual(fixed["cuts"], ["single", "merged"])
        self.assertEqual(fixed["clock_levels_mhz"], [1000, 2000])
        self.assertEqual(fixed["reference_ms"], 6.0)
        self.assertEqual(result["results"][0]["deadline_ms"], 6.0)
        self.assertAlmostEqual(result["results"][1]["deadline_ms"], 7.2)
        self.assertIn("dag_sha256", result["model_identity"])
        self.assertEqual(result["status"], "simulation-only/current-model-exploratory")

    def test_oversized_grid_and_invalid_spaces_are_rejected_before_simulation(self):
        cases = [
            {"max_static_vectors": 3},
            {"priority": [0, 0, 2]},
            {"cuts": ["merged", "merged"]},
            {"cuts": ["unknown"]},
            {"ctx": dict(self.ctx, levels=[1000])},
            {"ctx": dict(self.ctx, levels=[2000, 1000])},
            {"ctx": dict(self.ctx, levels=[500, 2000])},
            {"assignments": {"heft": (0, 0, 2), "own": (0, 1, 1)}},
            {"ctx": dict(self.ctx, k=0)},
        ]
        for arguments in cases:
            with self.subTest(arguments=arguments):
                self.evaluated.clear()
                with self.assertRaises(ValueError):
                    self.compare(**arguments)
                self.assertEqual(self.evaluated, [])

    def test_priority_must_preserve_dependencies(self):
        dependent = DAG([Task(0, "X", (), 0), Task(1, "X", (0,), 0), Task(2, "X", (), 0)])
        with self.assertRaisesRegex(ValueError, "topological"):
            self.compare(ctx=dict(self.ctx, dag=dependent), priority=[1, 0, 2])

    def test_comparison_restores_callers_default_dependency_semantics(self):
        for previous in (False, True):
            with self.subTest(previous=previous), patch.object(model, "DEFAULT_REGION_DEPS", previous):
                self.compare()
                self.assertEqual(model.DEFAULT_REGION_DEPS, previous)
                with self.assertRaises(ValueError):
                    self.compare(priority=[0, 0, 2])
                self.assertEqual(model.DEFAULT_REGION_DEPS, previous)

    def test_one_gpu_requires_no_mapping_refinement(self):
        context = dict(self.ctx, k=1)
        assignments = {"heft": (0, 0, 0), "own": (0, 0, 0)}
        # A real simulation avoids assumptions about two GPUs in the synthetic outcome table.
        result = compare_static_joint.compare(context, [0, 1, 2], ["single"], [20], [0], 7, 2, assignments=assignments)
        self.assertEqual(result["results"][0]["C_joint"][0]["used_calls"], 0)
        self.assertIn("one GPU", result["results"][0]["C_joint"][0]["cuts"][0]["skip_reason"])


if __name__ == "__main__":
    unittest.main()
