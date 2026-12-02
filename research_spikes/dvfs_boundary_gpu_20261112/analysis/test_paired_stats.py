# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import copy
import unittest

from paired_stats import empirical_static_pool, fixed_pair, plan_summary, validate_observations


def observations(dynamic_energy=97.0):
    return {
        block: {
            "reference": {"time_ms": 100.0, "energy_j": 120.0},
            "dynamic": {"time_ms": 104.0, "energy_j": dynamic_energy},
            "static_m0": {"time_ms": 104.9, "energy_j": 100.0},
            "static_m02": {"time_ms": 102.0, "energy_j": 110.0},
            "mean_late": {"time_ms": 106.0, "energy_j": 90.0},
        }
        for block in range(1, 6)
    }


class PairedStatsTests(unittest.TestCase):
    def test_three_percent_is_reported_without_advancement_gate(self):
        result = fixed_pair(observations(), "dynamic", "static_m0", "reference", 0.05)
        self.assertAlmostEqual(result["feasible_energy_difference_pct"], 3.0)
        self.assertEqual(result["bootstrap_resamples"], 3125)
        self.assertIsNone(result["benefit_magnitude_gate"])
        self.assertFalse(result["formal_identity_validation"])

    def test_small_positive_zero_and_negative_all_retained(self):
        for energy, expected in [(99.8, 0.2), (100.0, 0.0), (102.0, -2.0)]:
            with self.subTest(energy=energy):
                result = fixed_pair(observations(energy), "dynamic", "static_m0", "reference", 0.05)
                self.assertAlmostEqual(result["feasible_energy_difference_pct"], expected)

    def test_safety_margin_does_not_remove_strict_feasible_m0_control(self):
        result = empirical_static_pool(
            observations(), "dynamic", ["static_m0", "static_m02", "mean_late"], "reference", 0.05
        )
        self.assertEqual(result["best_strict_static"], "static_m0")
        self.assertAlmostEqual(result["feasible_energy_difference_pct"], 3.0)
        self.assertIsNone(result["confidence_interval"])
        self.assertFalse(result["all_static"]["mean_late"]["strict_feasible"])

    def test_late_dynamic_receives_no_feasible_energy_win(self):
        data = observations(80.0)
        for row in data.values():
            row["dynamic"]["time_ms"] = 105.001
        pair = fixed_pair(data, "dynamic", "static_m0", "reference", 0.05)
        self.assertAlmostEqual(pair["energy_difference_pct"], 20.0)
        self.assertIsNone(pair["feasible_energy_difference_pct"])
        self.assertIsNone(empirical_static_pool(data, "dynamic", ["static_m0"], "reference", 0.05)["feasible_energy_difference_pct"])

    def test_late_fixed_static_is_retained_but_not_feasible_win(self):
        result = fixed_pair(observations(), "dynamic", "mean_late", "reference", 0.05)
        self.assertIsNone(result["feasible_energy_difference_pct"])
        self.assertLess(result["energy_difference_pct"], 0)

    def test_ratio_of_medians_is_primary_not_median_paired_margin(self):
        data = observations()
        reference_times = [100.0, 101.0, 102.0, 200.0, 201.0]
        dynamic_times = [104.0, 105.0, 108.0, 150.0, 151.0]
        for block, ref_time, dyn_time in zip(range(1, 6), reference_times, dynamic_times):
            data[block]["reference"]["time_ms"] = ref_time
            data[block]["dynamic"]["time_ms"] = dyn_time
        summary = plan_summary(data, "dynamic", "reference", 0.05)
        self.assertFalse(summary["strict_feasible"])
        self.assertEqual(summary["paired_blocks_strict"], 4)
        self.assertAlmostEqual(summary["deadline_ms"], 107.1)

    def test_interval_resamples_same_indices_and_does_not_filter_late_blocks(self):
        data = observations()
        for block in range(1, 6):
            data[block]["dynamic"]["energy_j"] = 0.97 * (80 + block * 13)
            data[block]["static_m0"]["energy_j"] = 80 + block * 13
        data[1]["dynamic"]["time_ms"] = 110.0
        result = fixed_pair(data, "dynamic", "static_m0", "reference", 0.05)
        self.assertEqual(result["dynamic_summary"]["paired_blocks_strict"], 4)
        self.assertEqual(result["bootstrap_resamples"], 3125)
        for bound in result["pointwise_paired_bootstrap_95_pct"]:
            self.assertAlmostEqual(bound, 3.0)

    def test_missing_block_or_missing_plan_stops(self):
        data = observations()
        del data[5]
        with self.assertRaises(ValueError):
            validate_observations(data)
        data = observations()
        del data[3]["static_m0"]
        with self.assertRaises(ValueError):
            validate_observations(data)

    def test_nonfinite_nonpositive_and_boolean_counters_stop(self):
        for invalid in [float("nan"), float("inf"), 0, -1, True, "100"]:
            with self.subTest(invalid=invalid):
                data = observations()
                data[2]["dynamic"]["energy_j"] = invalid
                with self.assertRaises(ValueError):
                    validate_observations(data)

    def test_no_feasible_static_does_not_manufacture_win(self):
        result = empirical_static_pool(observations(), "dynamic", ["mean_late"], "reference", 0.05)
        self.assertIsNone(result["best_strict_static"])
        self.assertIsNone(result["feasible_energy_difference_pct"])

    def test_duplicate_physical_controls_stop(self):
        with self.assertRaises(ValueError):
            empirical_static_pool(observations(), "dynamic", ["static_m0", "static_m0"], "reference", 0.05)

    def test_invalid_slack_and_unknown_identity_stop(self):
        for slack in [-0.01, float("nan"), True, "0.05"]:
            with self.subTest(slack=slack):
                with self.assertRaises(ValueError):
                    plan_summary(observations(), "dynamic", "reference", slack)
        with self.assertRaises(ValueError):
            plan_summary(observations(), "unknown", "reference", 0.05)
        with self.assertRaises(ValueError):
            fixed_pair(observations(), "dynamic", "dynamic", "reference", 0.05)

    def test_inputs_not_mutated(self):
        data = observations()
        before = copy.deepcopy(data)
        fixed_pair(data, "dynamic", "static_m0", "reference", 0.05)
        self.assertEqual(data, before)


if __name__ == "__main__":
    unittest.main()
