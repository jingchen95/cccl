# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU positive/negative controls on SYNTHETIC fixtures only; none of these files is a GPU observation."""
import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import fixtures  # noqa: E402
import read_auxiliary as aux  # noqa: E402

FORBIDDEN = {"CALIBRATED_COMPONENTS", "FROZEN", "CALIBRATED_SELECTION_DRAFT_NOT_FROZEN", "PASS"}


def statuses(document):
    """Every value stored under a key named status/lag_status/time/energy/power/lag, recursively."""
    found = []
    if isinstance(document, dict):
        for key, value in document.items():
            if key in ("status", "lag_status", "time", "energy", "power", "lag") and isinstance(value, str):
                found.append(value)
            found += statuses(value)
    elif isinstance(document, list):
        for value in document:
            found += statuses(value)
    return found


def mutate_csv(path, transform):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        header, rows = reader.fieldnames, list(reader)
    rows = transform(rows)
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class AuxiliaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="boundary_auxiliary_test_")
        self.root = Path(self.temp.name).resolve()

    def tearDown(self):
        self.temp.cleanup()

    def build(self, runs=(("calibration", {}),), gpus=2, synthetic=True, approved=None, receipts=None):
        ids = fixtures.identity(self.root / "identity")
        if approved is not None:
            ids["approved"] = fixtures.save_json(self.root / "identity/approved_override.json", approved)
        tiny = fixtures.make_tiny_gate(self.root / "tiny", ids, gpus=gpus)
        bound = []
        self.expected = {}
        for label, options in runs:
            options = dict(options)
            keep_tiny = options.pop("tiny", True)
            expected = fixtures.make_run(self.root / label, ids, gpus=gpus, tiny=tiny if keep_tiny else None, **options)
            self.expected[label] = expected
            bound.append(fixtures.bind_run(self.root, label, expected, (receipts or {}).get(label)))
        self.ids = ids
        self.request, self.digest = fixtures.make_request(self.root, ids, bound, synthetic=synthetic)
        return self.request

    def observe(self):
        return aux.observe(self.request, self.digest)

    def assert_stop(self, text):
        result = self.observe()
        self.assertEqual(result["status"], "AUXILIARY_READ_STOPPED", json.dumps(result)[:400])
        self.assertFalse(result["formal_result"])
        self.assertIn(text, " ".join(result["errors"]))
        return result

    def app(self, label="calibration"):
        return self.root / label / "application"

    def run_dict(self, label="calibration"):
        """A revalidated run, for reader-level checks that do not depend on the validator catching a mutation."""
        validator = aux.load_validator(json.loads(self.request.read_text())["validator"], self.root)
        approved = aux.approved_identity(self.ids["approved"], self.root, True)
        run = json.loads(self.request.read_text())["runs"][0]
        return aux.validated_run(validator, run, self.root, approved, True)

    # Accepted paths: a complete synthetic diagnostic, never a calibration.
    def test_valid_synthetic_observations_are_partial_and_not_calibrated(self):
        self.build()
        result = self.observe()
        self.assertEqual(result["status"], "SYNTHETIC_AUXILIARY_OBSERVATIONS", result.get("errors"))
        self.assertFalse(result["formal_result"])
        self.assertFalse(result["calibrated_components"])
        self.assertFalse(result["frozen"])
        self.assertFalse(result["model_loadable"])
        self.assertFalse(FORBIDDEN & set(statuses(result)))
        self.assertEqual(result["components"]["dispatch"], {"time": "MISSING_EVIDENCE", "energy": "MISSING_EVIDENCE"})
        self.assertEqual(result["components"]["idle"], {"power": "MISSING_EVIDENCE"})
        self.assertEqual(result["components"]["shared_pull"]["energy"], "MISSING_EVIDENCE")
        self.assertEqual(result["components"]["drain_request"]["energy"], "MISSING_EVIDENCE")
        self.assertEqual(result["components"]["effective_clock"]["lag"], "FIRST_MATCH_UPPER_BOUND")

    def test_component_energy_is_missing_never_apportioned(self):
        self.build()
        result = self.observe()
        for key in ("shared_pull_energy", "drain_switch_energy", "incremental_dispatch", "idle_power"):
            self.assertEqual(result["not_derivable"][key]["status"], "MISSING_EVIDENCE")
        self.assertEqual(result["not_derivable"]["legacy_substitution"]["status"], "REFUSED")
        for record in result["shared_pull"]["records"] + result["switches"]["records"]:
            self.assertFalse([key for key in record if "energy" in key or "mj" in key.lower()], record)
        text = json.dumps(result)
        self.assertNotIn("energy_scale\":", text)
        self.assertNotIn("544", json.dumps(result["shared_pull"]) + json.dumps(result["switches"]))

    def test_gpu0_pull_has_no_copy_and_zero_span_retained(self):
        self.build()
        groups = {(g["gpu"], g["source"]): g for g in self.observe()["shared_pull"]["groups"]}
        self.assertEqual(groups[0, "gpu0_home_no_copy"]["measured_values_ms"], [0.0, 0.0, 0.0])
        self.assertEqual(groups[0, "gpu0_home_no_copy"]["median_ms"], 0.0)
        self.assertEqual(groups[1, "peer_copy_from_gpu0"]["measured_count"], 3)
        self.assertEqual(groups[1, "peer_copy_from_gpu0"]["warmup_values_excluded_ms"], [0.5])
        self.assertEqual(groups[1, "peer_copy_from_gpu0"]["requested_mhz_during_pull"], 1005)

    def test_four_gpus_are_reported_per_gpu_without_makespan_sum(self):
        self.build(gpus=4)
        result = self.observe()
        groups = result["shared_pull"]["groups"]
        self.assertEqual(sorted(g["gpu"] for g in groups), [0, 1, 2, 3])
        for group, value in zip(groups, (0.0, 0.5, 0.6, 0.7)):
            self.assertAlmostEqual(group["median_ms"], value, places=9)
        text = json.dumps(result["shared_pull"])
        self.assertNotIn("makespan_ms", text)
        self.assertNotIn("sum_ms", text)
        brackets = [r["window_start_bracket_ms"] for r in result["shared_pull"]["records"] if r["iteration"] == 1]
        self.assertTrue(all(low <= high for low, high in brackets))

    def test_inputs_are_fully_hashed_and_match_revalidation(self):
        self.build()
        result = self.observe()
        inputs = result["inputs"]
        self.assertEqual(inputs["request"]["sha256"], self.digest)
        self.assertEqual(inputs["reader_source_sha256"], aux.sha(aux.__file__))
        run = inputs["runs"][0]
        self.assertEqual(run["receipt"]["sha256"], aux.sha(run["receipt"]["path"]))
        for path, digest in run["read_files_sha256"].items():
            self.assertEqual(aux.sha(path), digest)
            if not path.endswith("plan.csv"):
                self.assertEqual(run["revalidated_evidence_sha256"][path], digest)
        self.assertEqual(run["tiny_gate_reference_sha256"], aux.sha(fixtures.REFERENCE))

    def test_switch_records_keep_request_return_and_first_match_bracket(self):
        self.build()
        records = self.observe()["switches"]["records"]
        record = next(r for r in records if r["direction"] == "down" and r["iteration"] == 1)
        self.assertEqual(record["effective"]["status"], "FIRST_MATCH_OBSERVED")
        query = record["effective"]["first_match_query_ms"]
        self.assertGreaterEqual(query[0], record["return_ms"])
        self.assertAlmostEqual(record["effective"]["lag_upper_bound_ms"], query[1] - record["return_ms"])
        self.assertTrue(record["effective"]["samples_during_request"])
        self.assertIn("predecessor_end_to_request_start_ms", record["drain_brackets"])
        self.assertEqual(aux.quantum(6.5), 1e-5)
        self.assertEqual(aux.quantum(12345.6), 0.1)
        self.assertEqual(record["timestamp_quantum_ms"], max(aux.quantum(record["request_start_ms"]), aux.quantum(record["return_ms"])))

    def test_unobserved_effective_clock_is_not_zero_lag(self):
        self.build(runs=(("calibration", {"lag": {(1, "down"): None}}),))
        result = self.observe()
        self.assertEqual(result["status"], "SYNTHETIC_AUXILIARY_OBSERVATIONS")
        down = [r for r in result["switches"]["records"] if r["gpu"] == 1 and r["direction"] == "down"]
        self.assertTrue(down and all(r["effective"]["status"] == "NOT_OBSERVED" for r in down))
        self.assertTrue(all(r["effective"]["lag_upper_bound_ms"] is None for r in down))
        group = next(g for g in result["switches"]["groups_by_direction"] if g["gpu"] == 1 and g["direction"] == "down")
        self.assertEqual(group["lag_status"], "MISSING_EVIDENCE")
        self.assertIsNone(group["lag_upper_bound_median_ms"])
        self.assertEqual(result["components"]["effective_clock"]["lag"], "PARTIAL_OR_MISSING")
        self.assertIn({"shape": group["shape"], "gpu": 1, "direction": "down", "status": "MISSING_EVIDENCE"},
                      result["components"]["effective_clock"]["missing_or_partial_gpu_directions"])

    def test_other_gpu_samples_are_not_borrowed(self):
        self.build(runs=(("calibration", {"lag": {(0, "up"): None}}),))
        records = self.observe()["switches"]["records"]
        self.assertTrue(all(r["effective"]["status"] == "NOT_OBSERVED" for r in records if r["gpu"] == 0 and r["direction"] == "up"))
        self.assertTrue(all(r["effective"]["status"] == "FIRST_MATCH_OBSERVED" for r in records if r["gpu"] == 1 and r["direction"] == "up"))

    def test_effective_search_refuses_another_gpu_samples(self):
        call = {"identity": (0, 3, 1005, 1410), "start_ms": 1.0, "end_ms": 1.5, "cost_ms": 0.5}
        foreign = [{"gpu": 1, "start_ms": 2.0, "end_ms": 2.05, "observed_mhz": 1410}]
        with self.assertRaisesRegex(aux.AuxiliaryStop, "cross-GPU"):
            aux.effective(call, 0, foreign, None, 10.0)
        with self.assertRaisesRegex(aux.AuxiliaryStop, "cross-GPU"):
            aux.same_domain(0, 1, "trace")

    def test_static_plan_reports_missing_directions(self):
        self.build(runs=(("calibration", {"spmm_mhz": 1410}),))
        result = self.observe()
        self.assertEqual(result["components"]["drain_request"]["time"], "MISSING_EVIDENCE")
        self.assertEqual(len(result["components"]["effective_clock"]["missing_or_partial_gpu_directions"]), 4)
        self.assertEqual(result["components"]["shared_pull"]["time"], "OBSERVED_GPU_EVENT_SPAN")

    def test_untraced_diagnostic_run_has_no_pull_evidence(self):
        self.build(runs=(("calibration", {"stage": "diagnostic", "trace": False}),))
        result = self.observe()
        self.assertEqual(result["shared_pull"]["per_run_status"]["calibration"], "MISSING_EVIDENCE")
        self.assertEqual(result["components"]["shared_pull"]["time"], "MISSING_EVIDENCE")
        self.assertTrue(result["switches"]["records"])
        self.assertTrue(all("drain_brackets" not in r for r in result["switches"]["records"]))

    def test_unlocked_target_is_not_matched(self):
        self.build(runs=(("calibration", {"gemm_mhz": 0}),))
        records = self.observe()["switches"]["records"]
        to_unlocked = [r for r in records if r["to_mhz"] == 0]
        self.assertTrue(to_unlocked and all(r["effective"]["status"] == "NOT_APPLICABLE_UNLOCKED_TARGET" for r in to_unlocked))
        self.assertTrue(all(r["direction"] == "unlocked_transition" for r in records))

    def test_post_window_samples_are_listed_separately(self):
        self.build()
        result = self.observe()
        after = result["switches"]["samples_after_window_end_diagnostic"]
        self.assertTrue(after)
        windows = {r["iteration"]: r["time_ms"] for r in result["whole_replay_energy_context"]["records"]}
        self.assertTrue(all(q[1] > windows[a["iteration"]] for a in after for q in a["queries"]))

    def test_two_runs_pool_by_shape_with_run_labels(self):
        self.build(runs=(("first", {}), ("second", {})))
        groups = self.observe()["shared_pull"]["groups"]
        self.assertTrue(all(g["runs"] == ["first", "second"] and g["measured_count"] == 6 for g in groups))

    # Identity and receipt controls.
    def test_wrong_approved_identity_stops(self):
        self.build(approved={"schema_version": 1, "kind": "boundary_approved_runtime",
                             "status": "SYNTHETIC_APPROVED_COMPILE_IDENTITY", "source_sha256": "0" * 64, "binary_sha256": "1" * 64})
        self.assert_stop("driver identity differs")

    def test_real_request_cannot_read_synthetic_runs(self):
        self.build(synthetic=False)
        self.assert_stop("status/synthetic scope differs")

    def test_fail_receipt_with_valid_looking_csv_stops(self):
        self.build(receipts={"calibration": {"status": "INVALID_RUN_EVIDENCE", "formal_result": False, "errors": ["x"]}})
        self.assert_stop("stored receipt is not VALID_RUN_EVIDENCE")

    def test_valid_receipt_but_failed_wrapper_stops(self):
        self.build()
        result = json.loads((self.root / "calibration/process_result.json").read_text())
        result["wrapper_exit_code"] = 1
        (self.root / "calibration/process_result.json").write_text(json.dumps(result))
        self.assert_stop("revalidation failed")

    def test_stale_receipt_after_file_change_stops(self):
        self.build()
        mutate_csv(self.app() / "clock_samples.csv", lambda rows: rows[:-1])
        self.assert_stop("stored receipt differs from recomputation")

    def test_receipt_binding_hash_stops(self):
        self.build()
        receipt = self.root / "calibration_receipt.json"
        receipt.write_text(receipt.read_text() + " ")
        self.assert_stop("receipt: bound file hash differs")

    def test_request_hash_and_validator_hash_stop(self):
        self.build()
        self.digest = "0" * 64
        self.assert_stop("request: bound file hash differs")
        self.build_request_with_validator_hash("f" * 64)
        self.assert_stop("validator: bound file hash differs")

    def build_request_with_validator_hash(self, digest):
        document = json.loads(self.request.read_text())
        document["validator"]["sha256"] = digest
        self.request.write_text(json.dumps(document))
        self.digest = aux.sha(self.request)

    def test_missing_tiny_gate_stops(self):
        self.build(runs=(("calibration", {"tiny": False}),))
        self.assert_stop("independent tiny gate required")

    def test_timing_and_verification_stages_are_not_read(self):
        self.build(runs=(("calibration", {"stage": "verification", "verify": True, "trace": False, "clocks": False}),))
        self.assert_stop("only calibration/diagnostic stages")

    def test_tiny_gate_receipt_change_stops(self):
        self.build()
        receipt = self.root / "tiny/reference_result.json"
        document = json.loads(receipt.read_text())
        document["errors"] = ["edited"]
        receipt.write_text(json.dumps(document))
        self.assert_stop("revalidation failed")

    # Trace and switch controls through the full path (validator and reader).
    def test_missing_pull_stops(self):
        self.build()
        mutate_csv(self.app() / "task_trace.csv", lambda rows: [r for r in rows if not (r["kind"] == "shared_pull" and r["gpu"] == "1" and r["iteration"] == "2")])
        self.assert_stop("revalidation failed")

    def test_missing_switch_direction_record_stops(self):
        self.build()
        mutate_csv(self.app() / "switches.csv", lambda rows: [r for r in rows if not (r["gpu"] == "0" and r["iteration"] == "1" and r["to_mhz"] == "1005")])
        self.assert_stop("revalidation failed")

    # Reader-level controls: the reader stops even if a weaker validator had accepted these bytes.
    def test_reader_stops_on_duplicate_missing_wrong_pull(self):
        self.build()
        base = self.run_dict()

        def is_pull(row):
            return row["kind"] == "shared_pull" and row["gpu"] == "1" and row["iteration"] == "2"

        def edit(**fields):
            return lambda rows: [dict(r, **fields) if is_pull(r) else r for r in rows]

        cases = {
            "duplicate span": lambda rows: rows + [dict(r) for r in rows if is_pull(r)],
            "shared_pull missing": lambda rows: [r for r in rows if not is_pull(r)],
            "shared_pull with a task": edit(task_id="7"),
            "iteration outside": edit(iteration="9"),
            "warm-up flag differs": edit(warmup="1"),
            "nonfinite": edit(end_ms="nan"),
            "inverted span": edit(start_ms="9", end_ms="1"),
        }
        for text, transform in cases.items():
            run = copy.deepcopy(base)
            run["data"]["task_trace.csv"] = transform(run["data"]["task_trace.csv"])
            with self.subTest(text), self.assertRaisesRegex(aux.AuxiliaryStop, text):
                aux.extract_pulls(run)

    def test_reader_stops_on_bad_switch_and_sample_rows(self):
        self.build()
        base = self.run_dict()
        window = aux.window_times(base["data"]["raw_runs.csv"], base["config"])
        cases = {
            ("switches.csv", "missing/duplicate/wrong-task"): lambda rows: rows[1:],
            ("switches.csv", "missing/duplicate/wrong-task "): lambda rows: rows + [dict(rows[0])],
            ("switches.csv", "missing/duplicate/wrong-task  "): lambda rows: [dict(rows[0], task_id="99")] + rows[1:],
            ("switches.csv", "iteration outside"): lambda rows: [dict(rows[0], iteration="7")] + rows[1:],
            ("switches.csv", "nonfinite"): lambda rows: [dict(rows[0], start_ms="inf")] + rows[1:],
            ("switches.csv", "inverted"): lambda rows: [dict(rows[0], end_ms="0")] + rows[1:],
            ("clock_samples.csv", "inverted query"): lambda rows: [dict(rows[0], end_ms="0", start_ms="0.5")] + rows[1:],
            ("clock_samples.csv", "nonmonotonic"): lambda rows: [rows[1], rows[0]] + rows[2:],
            ("clock_samples.csv", "nonfinite"): lambda rows: [dict(rows[0], start_ms="nan")] + rows[1:],
            ("trace_origins.csv", "inverted or post-window"): lambda rows: [dict(rows[0], host_begin_ms="0.5")] + rows[1:],
        }
        for (name, text), transform in cases.items():
            run = copy.deepcopy(base)
            run["data"][name] = transform(run["data"][name])
            with self.subTest(text), self.assertRaisesRegex(aux.AuxiliaryStop, text.strip()):
                aux.extract_switches(run, window)

    def test_raw_window_controls(self):
        self.build()
        base = self.run_dict()
        rows = base["data"]["raw_runs.csv"]
        with self.assertRaisesRegex(aux.AuxiliaryStop, "duplicate iteration"):
            aux.window_times(rows + [dict(rows[0])], base["config"])
        with self.assertRaisesRegex(aux.AuxiliaryStop, "missing iteration"):
            aux.window_times(rows[1:], base["config"])
        with self.assertRaisesRegex(aux.AuxiliaryStop, "nonfinite"):
            aux.window_times([dict(rows[0], time_ms="nan")] + rows[1:], base["config"])

    def test_cli_writes_new_file_and_refuses_overwrite_and_stop(self):
        self.build()
        script = str(Path(aux.__file__).resolve())
        out = self.root / "observations.json"
        done = subprocess.run([sys.executable, "-B", script, str(self.request), "--request-sha256", self.digest, "--out", str(out)],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(out.read_text())["status"], "SYNTHETIC_AUXILIARY_OBSERVATIONS")
        again = subprocess.run([sys.executable, "-B", script, str(self.request), "--request-sha256", self.digest, "--out", str(out)],
                               capture_output=True, text=True)
        self.assertEqual(again.returncode, 2)
        stopped = self.root / "stopped.json"
        failed = subprocess.run([sys.executable, "-B", script, str(self.request), "--request-sha256", "0" * 64, "--out", str(stopped)],
                                capture_output=True, text=True)
        self.assertEqual(failed.returncode, 3)
        self.assertFalse(stopped.exists())


if __name__ == "__main__":
    unittest.main()
