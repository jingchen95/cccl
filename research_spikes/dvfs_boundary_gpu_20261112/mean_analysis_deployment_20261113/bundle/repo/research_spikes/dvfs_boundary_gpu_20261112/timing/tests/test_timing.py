# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU wiring tests on SYNTHETIC fixtures. No GPU ELF, CUDA, NVML, upload or job is used."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import fixtures
import campaign
import run_timing
import analyze_timing


def arguments(freeze, sha, node, smi, output, budget=3600):
    process = fixtures.process
    return argparse.Namespace(freeze=freeze, freeze_sha256=sha, node_receipt=node, node_receipt_sha256=process.sha(node),
                              nvidia_smi=smi, nvidia_smi_sha256=process.sha(smi), output=output, budget_seconds=budget,
                              process_timeout_seconds=60, allow_synthetic=True)


class TimingWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="boundary_timing_cpu_")
        cls.base = Path(cls.temporary.name).resolve()
        cls.document = fixtures.freeze_document(cls.base)
        cls.freeze, cls.sha = fixtures.write_freeze(cls.base, cls.document)
        cls.node, cls.smi = fixtures.node_and_cleanup(cls.base)
        cls.timing = cls.base / "timing"
        with mock.patch.dict(os.environ, {"TIMING_FIXTURE_STATE": str(cls.base / "launches.txt")}):
            cls.state = run_timing.execute(arguments(cls.freeze, cls.sha, cls.node, cls.smi, cls.timing), fixtures.api())

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def analyse(self, timing, name):
        args = argparse.Namespace(freeze=self.freeze, freeze_sha256=self.sha, timing=timing,
                                  output=self.base / name, allow_synthetic=True)
        return analyze_timing.analyse(args, fixtures.api())

    def test_complete_five_blocks_in_frozen_order_then_analysis(self):
        self.assertEqual(self.state["status"], "TIMING_COMPLETE_PENDING_ANALYSIS")
        self.assertFalse(self.state["formal_result"])
        self.assertFalse(self.state["winner_declared"])
        self.assertEqual(self.state["valid_runs"], 75)
        actual = [(r["block"], r["position"], r["plan_id"]) for r in self.state["runs"]]
        self.assertEqual([list(item) for item in actual], [list(item) for item in self.state["frozen_order"]])
        self.assertTrue(all(r["process_status"] == "SYNTHETIC_PROCESS_COMPLETED_EVIDENCE_PENDING" for r in self.state["runs"]))
        self.assertEqual((self.base / "launches.txt").read_text(), "75")
        result = self.analyse(self.timing, "analysis_ok")
        self.assertEqual(result["status"], "SYNTHETIC_TIMING_ANALYSIS")
        self.assertFalse(result["formal_result"])
        self.assertIsNone(result["benefit_magnitude_gate"])
        self.assertEqual(result["multiplicity"]["primary_fixed_pairs"], 6)
        primary = {r["k"]: r for r in result["roles"] if r["primary"]}
        self.assertEqual(set(primary), {8, 16, 32})
        self.assertEqual(primary[32]["fixed_pairs"][0]["bootstrap_resamples"], 3125)
        self.assertAlmostEqual(primary[32]["fixed_pairs"][0]["feasible_energy_difference_pct"], 3.0)
        self.assertTrue((self.base / "analysis_ok/observations.csv").is_file())

    def test_late_and_negative_results_are_retained(self):
        result = json.loads((self.base / "analysis_ok/analysis.json").read_text()) if (self.base / "analysis_ok").exists() \
            else self.analyse(self.timing, "analysis_retained")
        primary = {r["k"]: r for r in result["roles"] if r["primary"]}
        late = primary[8]["fixed_pairs"][0]
        self.assertFalse(late["dynamic_summary"]["strict_feasible"])
        self.assertIsNone(late["feasible_energy_difference_pct"])
        self.assertGreater(late["energy_difference_pct"], 0)
        self.assertIsNone(primary[8]["static_pool"]["feasible_energy_difference_pct"])
        negative = primary[16]["fixed_pairs"][0]
        self.assertTrue(negative["dynamic_summary"]["strict_feasible"])
        self.assertAlmostEqual(negative["feasible_energy_difference_pct"], -2.5)
        relaxed = [r for r in result["roles"] if r["k"] == 8 and r["slack"] == 0.10 and r["prediction_margin"] == 0.0][0]
        self.assertEqual(relaxed["analysis_tier"], "secondary_sensitivity")
        self.assertIsNotNone(relaxed["fixed_pairs"][0]["feasible_energy_difference_pct"])

    def test_freeze_gaps_are_refused_before_any_output(self):
        def without_role(d):
            d["roles"].pop()

        def missing_block(d):
            del d["block_orders"]["5"]

        def repeated_plan(d):
            d["block_orders"]["2"][0] = d["block_orders"]["2"][1]

        def borrowed_reference(d):
            d["reference_by_k"]["8"] = "k16_reference"

        def unexplained_null(d):
            d["roles"][0]["dynamic_pick"] = None

        def duplicate_csv(d):
            d["plans"].append(dict(copy.deepcopy(d["plans"][0]), id="alias_copy"))
            for order in d["block_orders"].values():
                order.append("alias_copy")

        def empty_model(d):
            empty = self.base / "empty_model.json"
            empty.write_text("{}")
            d["model"] = {"path": "empty_model.json", "sha256": fixtures.process.sha(empty)}

        cases = {"draft status": lambda d: d.update(status="DRAFT_NOT_FROZEN"), "missing role": without_role,
                 "missing block": missing_block, "repeated plan in block": repeated_plan, "borrowed reference": borrowed_reference,
                 "null role without reason": unexplained_null, "duplicate physical CSV": duplicate_csv, "empty model": empty_model}
        for name, change in cases.items():
            with self.subTest(name):
                document = copy.deepcopy(self.document)
                change(document)
                path, sha = fixtures.write_freeze(self.base, document, "bad_freeze.json")
                output = self.base / "refused_output"
                with self.assertRaises(campaign.FreezeError):
                    run_timing.execute(arguments(path, sha, self.node, self.smi, output), fixtures.api())
                self.assertFalse(output.exists())

    def test_process_failure_keeps_actual_code_and_stops(self):
        output = self.base / "timing_failed"
        environment = {"TIMING_FIXTURE_STATE": str(self.base / "failed_launches.txt"), "TIMING_FIXTURE_FAIL_AT": "3"}
        with mock.patch.dict(os.environ, environment):
            state = run_timing.execute(arguments(self.freeze, self.sha, self.node, self.smi, output), fixtures.api())
        self.assertEqual(state["status"], "TIMING_PROCESS_FAILED")
        self.assertEqual(len(state["runs"]), 3)
        self.assertEqual(state["runs"][-1]["application_returncode"], 7)
        self.assertEqual(state["runs"][-1]["status"], "PROCESS_FAILED")
        self.assertEqual((output / "block1/002/run/exit_code.txt").read_text(), "7\n")
        self.assertTrue((output / "block1/002/run/application/SYNTHETIC_NOT_GPU_OUTPUT").is_file())
        self.assertEqual((self.base / "failed_launches.txt").read_text(), "3")
        with self.assertRaisesRegex(campaign.FreezeError, "not complete"):
            self.analyse(output, "analysis_failed")

    def test_wrong_order_and_changed_evidence_are_refused(self):
        api = fixtures.api()
        context = campaign.load_freeze(api, self.freeze, self.sha, allow_synthetic=True)
        later = campaign.flat_order(context)[2]
        gate = run_timing.launch_gate(api, context, self.node, later, completed=[])
        contract = {"campaign_position": {"block": later[0], "position": later[1], "plan_id": later[2]}}
        self.assertIn("previous runs do not follow the frozen block order", gate(contract, {}))
        swapped = self.base / "timing_swapped"
        shutil.copytree(self.timing, swapped)
        status = json.loads((swapped / "timing_status.json").read_text())
        status["runs"][0], status["runs"][1] = status["runs"][1], status["runs"][0]
        (swapped / "timing_status.json").write_text(json.dumps(status))
        with self.assertRaisesRegex(campaign.FreezeError, "actual order differs"):
            self.analyse(swapped, "analysis_swapped")
        # Wrapper evidence binds absolute paths, so the stored receipt is edited in place and restored.
        stored = self.timing / "block3/004/evidence.json"
        original = stored.read_bytes()
        receipt = json.loads(original)
        receipt["raw"]["1"]["energy_mj"] *= 0.9
        stored.write_text(json.dumps(receipt))
        try:
            with self.assertRaisesRegex(campaign.FreezeError, "stored evidence differs"):
                self.analyse(self.timing, "analysis_edited")
        finally:
            stored.write_bytes(original)

    def test_preview_budget_is_composition_only(self):
        args = arguments(self.freeze, self.sha, self.node, self.smi, self.base / "never_created", budget=60)
        context, _, _, _, plan = run_timing.prepare(args, fixtures.api())
        self.assertEqual((plan["processes"], plan["replays"]), (75, 150))
        self.assertFalse(plan["budget_covers_predicted_lower_bound"])
        self.assertIn("not a walltime guarantee", plan["scope"])
        with self.assertRaisesRegex(campaign.FreezeError, "budget"):
            run_timing.execute(args, fixtures.api())
        self.assertFalse((self.base / "never_created").exists())


if __name__ == "__main__":
    unittest.main()
