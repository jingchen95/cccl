# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
import unittest
import generate_plans as plans
import analyze


class BreakEvenTests(unittest.TestCase):
    def test_only_policy_varies(self):
        for gpu in (1, 2):
            for tail in (False, True):
                reference = plans.fingerprint(plans.rows(8, gpu, tail, "uniform_low"))
                for policy in plans.POLICIES:
                    self.assertEqual(plans.fingerprint(plans.rows(8, gpu, tail, policy)), reference)

    def test_application_tail_has_no_validation(self):
        measured = plans.rows(2, 2, True, "heterogeneous")
        self.assertEqual(len(measured), 8)
        self.assertFalse(any(analyze.repair.validation(r["symbol"]) for r in measured))
        verified = plans.rows(2, 2, True, "heterogeneous", True)
        self.assertEqual(len(verified), 11)
        self.assertTrue(all(r["frequency_mhz"] == 0 for r in verified if analyze.repair.validation(r["symbol"])))

    def test_three_states_only_and_concurrency(self):
        rows = plans.rows(4, 2, True, "heterogeneous")
        self.assertEqual({r["frequency_mhz"] for r in rows}, {720, 2520})
        self.assertEqual({r["gpu"] for r in rows}, {0, 1})
        self.assertTrue({r["region_id"] for r in rows if r["gpu"] == 0}.isdisjoint(
            {r["region_id"] for r in rows if r["gpu"] == 1}))

    def test_global_application_work_unchanged_by_gpu_count(self):
        one = plans.rows(8, 1, True, "heterogeneous")
        two = plans.rows(8, 2, True, "heterogeneous")
        self.assertEqual([r["symbol"] for r in one], [r["symbol"] for r in two])

    def test_true_crossover_bracket(self):
        rows = [dict(gpu_count="1", pattern="LOW_HIGH", actual_high_useful_ms=t,
                     delta_time_pct=delta, delta_energy_pct=-1, delta_edp_pct=-1,
                     time_range_separated_win=delta > 0) for t,delta in ((2,-10),(10,-3),(20,5))]
        result = analyze.crossovers(rows)[0]
        self.assertEqual(result["first_winning_high_useful_ms"], 20)
        self.assertEqual(result["previous_nonwinning_high_useful_ms"], 10)
        self.assertNotIn("exact_interpolated_crossover", result)

    def test_unresolved_does_not_become_zero_benefit(self):
        self.assertEqual(analyze.benefit("n.a.", 10), "n.a.")
        self.assertEqual(analyze.benefit(10, 8), 20)


if __name__ == "__main__":
    unittest.main()
