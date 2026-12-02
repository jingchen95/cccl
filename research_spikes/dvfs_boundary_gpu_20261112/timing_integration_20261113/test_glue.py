"""Four focused CPU checks; all model/run observations are SYNTHETIC."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import glue


class Checks(unittest.TestCase):
    def test_null_reasons_preserve_all_choices(self):
        role = {field: None for field in glue.NULL_FIELDS}
        role.update(k=8, slack=.05, prediction_margin=0, missing_reason="no dynamic candidate")
        result = glue.reasons(role)
        self.assertEqual(set(result["missing_reason"]), set(glue.NULL_FIELDS))
        self.assertEqual({k: v for k, v in result.items() if k != "missing_reason"}, {k: v for k, v in role.items() if k != "missing_reason"})

    def test_synthetic_draft_cannot_produce_actual_freeze(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            draft = base / "draft.json"
            draft.write_text(json.dumps({"status": "DRAFT_NOT_FROZEN", "synthetic": True, "kind": "boundary_campaign_model_draft"}))
            request = base / "request.json"
            request.write_text(json.dumps({"schema_version": 1, "kind": "boundary_timing_freeze_request", "model_draft": glue.ref(draft)}))
            with self.assertRaisesRegex(ValueError, "actual unfrozen"):
                glue.compose(request, glue.sha(request), base / "output", freeze=True)
            self.assertFalse((base / "output").exists())

    def test_node_ttl_and_explicit_rounded_validator_contract(self):
        campaign, _, _ = glue.delivered()
        api = campaign.tools()
        now = datetime.now(timezone.utc)
        node = {"synthetic": False, "valid_from_utc": (now - timedelta(seconds=1)).isoformat(),
                "valid_until_utc": (now + timedelta(seconds=100)).isoformat()}
        glue.check_ttl(node, 80, api["process"], now=now)
        with self.assertRaises(ValueError):
            glue.check_ttl(node, 100, api["process"], now=now)
        validator_path = glue.ROOT / "capture_analysis_2248600/validate_evidence_rounded.py"
        self.assertEqual(glue.sha(validator_path), glue.ROUNDED_SHA)
        rounded = glue.module("integration_test_rounded", validator_path)
        self.assertTrue(callable(rounded.validate_run))
        with TemporaryDirectory() as directory:
            base = Path(directory)
            node_path = base / "node.json"
            node_path.write_text(json.dumps(node))
            proxy = glue.ProcessProxy(api["process"], glue.ref(validator_path))
            config = campaign.campaign_config(8)
            for name in ("binding.json", "plan.csv"):
                (base / name).write_text("SYNTHETIC contract binding only")
            contract = proxy.make_contract(base / "binding.json", node_path, base / "plan.csv", config,
                                           synthetic=False, timeout_seconds=600)
            self.assertEqual(contract["evidence_validator"], glue.ref(validator_path))
            self.assertIn(glue.ref(validator_path), contract["additional_artifacts"])
            self.assertLess(contract["timeout_seconds"], 100)

    def test_predicted_late_dynamic_keeps_same_cut_mean_diagnostic(self):
        campaign, _, analyzer = glue.delivered()
        stats = campaign.tools()["stats"]
        # Actual statistics helper, declared synthetic five-block observations.
        observations = {b: {"r": {"time_ms": 100, "energy_j": 10},
                            "s": {"time_ms": 104, "energy_j": 8},
                            "m": {"time_ms": 110, "energy_j": 7.5},
                            "d": {"time_ms": 109, "energy_j": 7}}
                        for b in range(1, 6)}
        role = dict(k=8, slack=.05, prediction_margin=0, primary=True, static_pick="s", dynamic_pick=None,
                    mean_control="m", portfolio_pick="s", dynamic_diagnostic="d", missing_reason={"dynamic_pick": "predicted late"})
        context = {"roles": [role], "reference_by_k": {8: "r"}, "unlocked_by_k": {8: "r"},
                   "plans": {p: {"k": 8, "static": p != "d"} for p in ("r", "s", "m", "d")}}
        result = glue.diagnostic_pairs(analyzer, {"stats": stats}, context, observations)[0]
        pair = next(p for p in result["fixed_pairs"] if p["comparison"] == "predicted_late_dynamic_diagnostic_vs_same_cut_mean_control")
        self.assertTrue(pair["exploratory"])
        self.assertEqual(pair["analysis_tier"], "secondary_diagnostic")
        self.assertIsNone(result["roles"]["dynamic_pick"])


if __name__ == "__main__":
    unittest.main()
