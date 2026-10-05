#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest
import csv
import tempfile
from pathlib import Path
from measurement_repair_v2 import energy_statistics, closure, replay_key, compare, analyze_plan, dlrm_predictions, NA
from generate_crossover_plans import tasks, make_assignments


class MeasurementRepairTests(unittest.TestCase):
    def test_validation_never_requests_clock(self):
        for family in ("task_level", "stage_wave", "partition_local"):
            for policy in ("uniform_mid", "uniform_high", "heterogeneous"):
                workload = tasks(8)
                assignments = make_assignments(workload, family, 2, policy, 2)
                for task in workload:
                    if task.operator in {"READOUT", "OUTPUT"}:
                        self.assertEqual(assignments[task.task_id][2], 0)
        assignments = make_assignments(tasks(4), "partition_local", 1, "heterogeneous", 2)
        self.assertEqual(assignments[0][2], 1500)
        self.assertEqual(assignments[1][2], 1500)
        self.assertEqual(assignments[0][0], assignments[1][0])
        self.assertNotEqual(assignments[0][0], assignments[2][0])

    def test_zero_batch_invalidates_all_energy(self):
        rows = [dict(iteration=str(i), warmup="0", gpu="0", batch_energy_before_mJ="100",
                     batch_energy_after_mJ="200", batch_energy_delta_mJ="100", batch_replays="10",
                     batch_window_ms="1000", status="POSITIVE_COUNTER_DELTA") for i in range(5)]
        self.assertEqual(energy_statistics(rows)["energy_mj_median"], 10)
        rows[2]["batch_energy_after_mJ"] = "100"
        rows[2]["batch_energy_delta_mJ"] = "0"
        self.assertEqual(energy_statistics(rows)["energy_mj_median"], NA)

    def test_short_energy_window_unresolved(self):
        rows = [dict(iteration=str(i), warmup="0", gpu="0", batch_energy_before_mJ="100",
                     batch_energy_after_mJ="200", batch_energy_delta_mJ="100", batch_replays="10",
                     batch_window_ms="10", status="POSITIVE_COUNTER_DELTA") for i in range(5)]
        self.assertEqual(energy_statistics(rows)["energy_mj_median"], NA)

    def test_replay_id_not_batch_id(self):
        self.assertEqual(replay_key(dict(replay_id="17", iteration="2")), 17)
        self.assertEqual(replay_key(dict(iteration="17")), 17)

    def test_barrier_reachability(self):
        self.assertEqual(closure(range(4), [(0, 1), (1, 2)])[0], {1, 2})

    def test_no_unresolved_energy_crossover(self):
        plans = [dict(plan_id="x_" + policy, measurement_status="PASS", measured_total_time_ms=time, dvfs_policy_semantics="true_application_heterogeneity" if policy == "heterogeneous" else "uniform_application_frequency",
                      energy_mj_median=NA, edp_mj_ms=NA)
                 for policy, time in (("uniform_mid", 10), ("uniform_high", 8), ("heterogeneous", 9))]
        comparisons = compare(plans)
        self.assertEqual(next(row for row in comparisons if row["metric"] == "energy_mj_median")["benefit_percent"], NA)
        self.assertEqual(next(row for row in comparisons if row["metric"] == "measured_total_time_ms")["best_uniform_plan"], "x_uniform_high")

    def test_transition_replay_join_and_contamination(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            raw = base / "synthetic_plan" / "measurement"
            raw.mkdir(parents=True)
            def emit(name, rows):
                with (raw / name).open("w", newline="") as output:
                    writer = csv.DictWriter(output, rows[0].keys())
                    writer.writeheader(); writer.writerows(rows)
            (raw / "summary.txt").write_text("workload=GNN\nclocks_reset=true\ngraph_exec_reused=true\nactual_peer_copy_bytes=0\n")
            (raw / "logical_dag.dot").write_text("digraph {t0;}")
            emit("logical_tasks.csv", [dict(task_id=0, symbol="GNN_GEMM_P0")])
            emit("task_regions.csv", [dict(task_id=0, region_id=0)])
            emit("region_handles.csv", [dict(region_id=0, gpu=0, target_core_clock_mhz=2520)])
            accounting, launch, change = [], [], []
            for rid, duration in ((1, 2), (2, 4)):
                origin = rid * 20000000
                accounting.append(dict(replay_id=rid, iteration=1, warmup=0, wall_start_ns=origin,
                                       wall_end_ns=origin+10000000, wall_ms=10, dvfs_transition_count=1,
                                       dvfs_transition_ms=duration, region_count=1, p2p_copy_count=0, p2p_bytes=0, p2p_ms_sum=0))
                launch.append(dict(replay_id=rid, iteration=1, region_id=0, launched_at_ns=origin+duration*1000000+1,
                                   execution_ms=1, peer_copy_ms=0))
                change.append(dict(replay_id=rid, iteration=1, region_id=0, gpu=0, old_mhz=720, new_mhz=2520,
                                   wait_start_ns=origin, start_ns=origin, end_ns=origin+duration*1000000))
            emit("replay_accounting.csv", accounting)
            emit("region_launches.csv", launch)
            emit("dvfs_transitions.csv", change)
            plan, per_gpu, epochs, _, audit, _ = analyze_plan(raw, base / "derived", [])
            self.assertEqual([row["dvfs_transition_ms_sum"] for row in per_gpu], [2, 4])
            self.assertEqual(plan["dvfs_transition_ms_median"], 3)
            self.assertTrue(all(row["status"] == "PASS" for row in audit if row["check"] == "same_replay_containment_and_counts"))
            self.assertEqual([row["useful_over_transition"] for row in epochs if row["transition_into_epoch_ms"]], [0.5, 0.25])
            # A matching ID with another replay's timestamp must FAIL, never be ignored.
            change[0]["start_ns"] = change[1]["start_ns"]
            change[0]["end_ns"] = change[1]["end_ns"]
            emit("dvfs_transitions.csv", change)
            *_, audit, _ = analyze_plan(raw, base / "contaminated", [])
            self.assertTrue(any(row["status"] == "FAIL" and row["check"] == "same_replay_containment_and_counts" for row in audit))

    def test_dlrm_logical_byte_cut(self):
        study = Path(__file__).resolve().parents[1]
        configuration = "batch=131072;dense_width=512;embedding_branches=4;table_rows=1048576;embedding_width=128;top_width=256"
        for gpu, expected in ((1, 0), (2, 128 * 1024**2), (4, 192 * 1024**2)):
            with (study / "plans" / "dlrm" / f"task_level_g{gpu}_uniform_mid.csv").open(newline="") as source:
                rows = list(csv.DictReader(source))
            symbols = {int(row["task_id"]): row["symbol"] for row in rows}
            assignment = {int(row["task_id"]): int(row["region_id"]) for row in rows}
            regions = {int(row["region_id"]): dict(gpu=int(row["gpu"])) for row in rows}
            _, predicted, _, _ = dlrm_predictions("test", dict(configuration=configuration), symbols, assignment, regions, [])
            self.assertEqual(predicted, expected)


if __name__ == "__main__":
    unittest.main()
