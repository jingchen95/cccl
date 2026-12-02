# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Synthetic CPU fixtures only. None of these files represent GPU observations."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

import validate_evidence as gate


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "executor/reference.py"
spec = importlib.util.spec_from_file_location("fixture_reference", REFERENCE)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def write_csv(path, header, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def mutate_csv(path, transform):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        header, rows = reader.fieldnames, list(reader)
    rows = transform(rows)
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, header, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def write_wrapper(base, expected):
    """Explicitly synthetic wrapper observations, never actual execution."""
    def save(name, value):
        path = base / name
        path.write_text(json.dumps(value))
        return {"path": str(path), "sha256": gate.sha(path)}
    binding = save("runtime_binding.json", {"schema_version": 1, "kind": "boundary_runtime_binding", "synthetic": True,
                                           "binary": {"path": expected["binary_path"], "sha256": expected["binary_sha256"]},
                                           "driver_source": {"path": expected["source_path"], "sha256": expected["source_sha256"]}})
    devices = [{"cuda_index": gpu, "uuid": f"GPU-SYNTHETIC-{gpu}", "pci_bus_id": f"0000:{gpu+1:02x}:00.0",
                "memory_total_bytes": (16 << 30) + 1024, "cuda_total_bytes": 16 << 30}
               for gpu in range(expected["config"]["gpus"])]
    node = save("node_receipt.json", {"devices": devices, "synthetic": True})
    contract = save("contract.json", {"schema_version": 1, "kind": "boundary_process_contract", "stage": expected["stage"], "synthetic": True,
                                     "config": expected["config"], "runtime_binding": binding, "node_receipt": node,
                                     "plan": {"path": expected["plan_path"], "sha256": expected["plan_sha256"]}})
    expected.update(contract_sha256=contract["sha256"], synthetic=True)
    argv = json.loads((base / "argv.json").read_text())
    invocation = {"schema_version": 1, "stage": expected["stage"], "synthetic": True, "contract": contract,
                  "runtime_binding": binding, "node_receipt": node, "config": expected["config"], "argv": argv,
                  "driver_output": str(base / "application")}
    for role, key in (("plan", "executed_plan"), ("binary", "binary"), ("source", "source")):
        invocation[key] = {"path": expected[f"{role}_path"], "sha256": expected[f"{role}_sha256"]}
    save("invocation.json", invocation)
    save("process_result.json", {"schema_version": 1, "status": "SYNTHETIC_PROCESS_COMPLETED_EVIDENCE_PENDING",
                                 "application_returncode": 0, "wrapper_exit_code": 0, "formal_result": False,
                                 "synthetic": True, "stage": expected["stage"], "contract_sha256": contract["sha256"],
                                 "preflight": "IDENTITIES_AND_ALLOCATION_MATCH", "postflight": "IDENTITIES_AND_ALLOCATION_MATCH",
                                 "issues": [], "interrupted_signal": None, "timed_out": False,
                                 "cleanup": {"status": "NOT_REQUESTED"}})


def fixture(base, verify=False, trace=True, dump=False, clocks=True, stage="calibration", gpus=1, static=False):
    base = base.resolve()
    base.mkdir()
    app = base / "application"; app.mkdir()
    binary, source, plan = base / "fake_binary", base / "fake_source", base / "plan.csv"
    binary.write_bytes(b"SYNTHETIC binary identity only; never executed")
    source.write_bytes(b"SYNTHETIC source identity only")
    config = dict(propagation_steps=1, dense_steps=1, rows=2, nnz_per_row=2, features=2, batches=4 * gpus,
                  gpus=gpus, slots_per_gpu=2, warmup=1, repeats=2, clock_sample_ms=10 if clocks else 0,
                  trace=trace, verify=verify, dump_full=dump, allow_clocks=clocks)
    plan_rows = []
    for batch in range(config["batches"]):
        for step in range(2):
            gpu = batch % gpus
            slot = 2 * gpu + (batch // gpus) % 2
            plan_rows.append([2 * batch + step, "spmm" if step == 0 else "gemm", batch, step, slot,
                              gpu, 0, 2 * batch + step, 1410 if static else 1005 if step == 0 else 1410, 2, 2, 2])
    write_csv(plan, gate.PLAN_HEADER, plan_rows)
    expected = dict(stage=stage, config=config, binary_path=str(binary), binary_sha256=gate.sha(binary),
                    source_path=str(source), source_sha256=gate.sha(source), plan_path=str(plan), plan_sha256=gate.sha(plan),
                    node_gpus={str(gpu): {"uuid": f"GPU-SYNTHETIC-{gpu}", "pci_bus": f"0000:{gpu+1:02x}:00.0", "cuda_total_bytes": 16 << 30}
                               for gpu in range(gpus)},
                    clock_coverage_policy={"min_samples_per_gpu": 5, "max_gap_ms": 15})
    argv = gate.expected_argv(binary, plan, app, config)
    (base / "argv.json").write_text(json.dumps(argv)); (base / "exit_code.txt").write_text("0\n")
    metadata = dict(gate.FIXED_METADATA)
    metadata.update({key: str(value) for key, value in config.items() if key in gate.CONFIG_NUMBERS})
    metadata.update({key: str(int(value)) for key, value in config.items() if key in gate.CONFIG_FLAGS})
    metadata.update(mode="verification" if verify else "measurement", plan_source=str(plan),
                    verification_scope="finite/nonzero outputs; independent comparison still required" if verify else "none")
    (app / "execution.txt").write_text("".join(f"{key}={value}\n" for key, value in metadata.items()))
    tasks, pattern, fingerprint = gate.read_plan(plan, config)
    expected["structure_sha256"] = fingerprint
    raw, switches, traces, origins, samples, verification, clock_samples = [], [], [], [], [], [], []
    for iteration in range(3):
        warm = int(iteration == 0)
        raw.append([iteration, warm, 100, 0 if verify else 100,
                    ";".join(f"{gpu}={0 if verify else 100/gpus}" for gpu in range(gpus)), len(pattern),
                    ";".join(f"{gpu}=1410" for gpu in range(gpus))])
        cursor = {gpu: 1.0 + 200 * gpu for gpu in range(gpus)}
        prior = {gpu: next(task["frequency_mhz"] for task in tasks if task["gpu"] == gpu) for gpu in range(gpus)}
        iteration_switches = []
        if trace:
            for gpu in range(gpus):
                traces.append([iteration, warm, -1, "shared_pull", -1, -1, -1, gpu, 0, 200 * gpu, cursor[gpu]])
                origins.append([iteration, warm, gpu, -1.0 - 200 * gpu, -.9 - 200 * gpu])
        for task in tasks:
            gpu = task["gpu"]
            if clocks and task["frequency_mhz"] != prior[gpu]:
                begin, end = cursor[gpu] - 200 * gpu - .8, cursor[gpu] - 200 * gpu - .3
                item = [iteration, warm, gpu, task["task_id"], prior[gpu], task["frequency_mhz"], task["frequency_mhz"], begin, .5, end]
                switches.append(item); iteration_switches.append(item)
                cursor[gpu] += .8
            prior[gpu] = task["frequency_mhz"]
            if task["step"] == 0:
                if trace:
                    traces.append([iteration, warm, -1, "init", task["batch"], -1, -1, gpu, 0, cursor[gpu], cursor[gpu] + .5])
                cursor[gpu] += .5
            if trace:
                traces.append([iteration, warm, task["task_id"], task["kind"], task["batch"], task["step"], task["region_id"], gpu, 0, cursor[gpu], cursor[gpu] + 2])
            cursor[gpu] += 2
        if clocks:
            for start in range(0, 100, 10):
                for gpu in range(gpus):
                    completed = [row for row in iteration_switches if row[2] == gpu and row[-1] <= start]
                    requested = completed[-1][5] if completed else next(task["frequency_mhz"] for task in tasks if task["gpu"] == gpu)
                    clock_samples.append([iteration, warm, gpu, start, start + .1, requested])
        if verify:
            for batch in range(config["batches"]):
                output = [reference.f32(value) for value in reference.reference(2, 2, 2, batch, 1, 1)]
                filename = f"output_i{iteration}_b{batch}.f32" if dump else ""
                if dump:
                    (app / filename).write_bytes(struct.pack("<4f", *output))
                verification.append([iteration, warm, batch, sum(output), sum(value * value for value in output), min(output), max(output), 1, 1, filename])
                for sample in range(64):
                    index = 0 if sample == 0 else 3 if sample == 1 else (sample * 2654435761 + 12345) % 4
                    samples.append([iteration, warm, batch, sample, index, output[index]])
    values = {"raw_runs.csv": raw, "switches.csv": switches, "task_trace.csv": traces, "trace_origins.csv": origins,
              "verification.csv": verification, "samples.csv": samples, "clock_samples.csv": clock_samples,
              "memory.csv": [[gpu, f"GPU-SYNTHETIC-{gpu}", f"0000:{gpu+1:02x}:00.0", 16 << 30, 14 << 30, 124, 128, 2, 13 << 30]
                             for gpu in range(gpus)]}
    for name, rows in values.items():
        write_csv(app / name, gate.HEADERS[name], rows)
    write_wrapper(base, expected)
    return expected


def tiny_gate(base):
    expected = fixture(base, verify=True, trace=False, dump=True, clocks=False, stage="verification")
    result = reference.compare_directory(base / "application")
    assert result["status"] == "PASS", result
    receipt = base / "reference_result.json"; receipt.write_text(json.dumps(result))
    return dict(wrapper_dir=str(base), expected=expected, reference_path=str(REFERENCE), reference_sha256=gate.sha(REFERENCE),
                receipt_path=str(receipt), receipt_sha256=gate.sha(receipt))


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="boundary_evidence_test_")
        self.root = Path(self.temp.name)
        self.wrapper = self.root / "run"
        self.expected = fixture(self.wrapper)

    def tearDown(self):
        self.temp.cleanup()

    def result(self):
        return gate.validate_run(self.wrapper, self.expected)

    def assert_invalid(self, text=None):
        result = self.result()
        self.assertEqual(result["status"], "INVALID_RUN_EVIDENCE", result)
        self.assertFalse(result["formal_result"])
        if text:
            self.assertIn(text, " ".join(result["errors"]))

    def test_valid_calibration_covers_trace_switches_and_clocks(self):
        result = self.result()
        self.assertEqual(result["status"], "VALID_RUN_EVIDENCE", result)
        self.assertFalse(result["formal_result"])
        self.assertEqual(result["trace"]["spans"], 39)
        self.assertFalse(result["clocks"]["clock_attainment_proven"])

    def test_two_gpu_event_domains_and_calls_are_independent(self):
        self.wrapper = self.root / "two_gpu"; self.expected = fixture(self.wrapper, gpus=2)
        result = self.result()
        self.assertEqual(result["status"], "VALID_RUN_EVIDENCE", result)
        self.assertEqual(result["trace"]["origins"], 6)
        # GPU1 event times are >200ms while host completion is100ms: its
        # pre-window origin is200ms earlier. Comparing raw cross-GPU events
        # would incorrectly reject this valid bracketed fixture.
        self.assertEqual(len(result["clocks"]["coverage"]), 6)

    def test_static_plan_must_have_zero_switch_rows(self):
        self.wrapper = self.root / "static"; self.expected = fixture(self.wrapper, static=True)
        self.assertEqual(self.result()["status"], "VALID_RUN_EVIDENCE")
        path = self.wrapper / "application/switches.csv"
        write_csv(path, gate.HEADERS["switches.csv"], [[0, 1, 0, 1, 1005, 1410, 1410, 10, 1, 11]])
        self.assert_invalid("switch")

    def test_binary_plan_or_source_changed_is_rejected(self):
        for role in ("binary", "plan", "source"):
            with self.subTest(role=role):
                path = Path(self.expected[f"{role}_path"])
                original = path.read_bytes(); path.write_bytes(original + b"changed")
                self.assert_invalid("hash differs")
                path.write_bytes(original)

    def test_exit_missing_failure_or_not_launched_rejected(self):
        for value in ("1", "-15", "NOT_LAUNCHED"):
            (self.wrapper / "exit_code.txt").write_text(value)
            self.assert_invalid("exit")
        (self.wrapper / "exit_code.txt").unlink()
        self.assert_invalid()

    def test_wrapper_cleanup_or_postflight_failure_cannot_hide_behind_app_zero(self):
        path = self.wrapper / "process_result.json"; original = json.loads(path.read_text())
        for patch in ({"wrapper_exit_code": 2}, {"cleanup": {"status": "FAIL", "exit_code": 1}},
                      {"postflight": "FAIL"}, {"issues": ["allocation expired"]}, {"interrupted_signal": 15},
                      {"timed_out": True}, {"status": "SYNTHETIC_PROCESS_FAILED"}):
            with self.subTest(patch=patch):
                path.write_text(json.dumps(dict(original, **patch)))
                self.assert_invalid("wrapper")

    def test_wrapper_missing_or_forged_contract_invocation_rejected(self):
        path = self.wrapper / "invocation.json"; original = json.loads(path.read_text())
        for patch in ({"argv": ["different"]}, {"driver_output": "/different"},
                      {"executed_plan": {"path": self.expected["plan_path"], "sha256": "0" * 64}}):
            path.write_text(json.dumps(dict(original, **patch))); self.assert_invalid("wrapper")
        path.write_text(json.dumps(original)); path.unlink(); self.assert_invalid()

    def test_wrapper_contract_and_actual_referenced_files_are_reread(self):
        for name in ("contract.json", "runtime_binding.json", "node_receipt.json"):
            with self.subTest(name=name):
                path = self.wrapper / name; original = path.read_bytes()
                path.write_bytes(original + b" "); self.assert_invalid("wrapper")
                path.write_bytes(original)
        del self.expected["contract_sha256"]; self.assert_invalid()

    def test_wrapper_synthetic_cannot_masquerade_as_real(self):
        self.expected["synthetic"] = False
        self.assert_invalid("synthetic")

    def test_wrapper_relative_references_use_original_contract_directory(self):
        base = self.wrapper.resolve()
        binding_path = base / "runtime_binding.json"
        binding = json.loads(binding_path.read_text())
        for key in ("binary", "driver_source"):
            binding[key]["path"] = Path(binding[key]["path"]).name
        binding_path.write_text(json.dumps(binding))
        contract_path = base / "contract.json"; contract = json.loads(contract_path.read_text())
        contract["runtime_binding"] = {"path": "runtime_binding.json", "sha256": gate.sha(binding_path)}
        contract["node_receipt"]["path"] = "node_receipt.json"
        contract_path.write_text(json.dumps(contract))
        digest = gate.sha(contract_path); self.expected["contract_sha256"] = digest
        invocation_path = base / "invocation.json"; invocation = json.loads(invocation_path.read_text())
        invocation.update(runtime_binding=contract["runtime_binding"], node_receipt=contract["node_receipt"])
        invocation["contract"]["sha256"] = digest
        invocation_path.write_text(json.dumps(invocation))
        result_path = base / "process_result.json"; result = json.loads(result_path.read_text())
        result["contract_sha256"] = digest; result_path.write_text(json.dumps(result))
        self.assertEqual(self.result()["status"], "VALID_RUN_EVIDENCE")

    def test_wrapper_duplicate_json_keys_and_nonobjects_rejected(self):
        path = self.wrapper / "process_result.json"; original = path.read_text()
        path.write_text(original[:-1] + ', "wrapper_exit_code":0}')
        self.assert_invalid("duplicate JSON")
        path.write_text("[]"); self.assert_invalid("object")

    def test_wrapper_missing_completion_flags_fail_closed(self):
        path = self.wrapper / "process_result.json"; original = json.loads(path.read_text())
        for key in ("issues", "interrupted_signal", "timed_out", "cleanup"):
            patch = dict(original); del patch[key]; path.write_text(json.dumps(patch)); self.assert_invalid()

    def test_argv_shape_and_duplicate_flags_rejected(self):
        path = self.wrapper / "argv.json"; original = json.loads(path.read_text())
        wrong = original.copy(); wrong[wrong.index("--rows") + 1] = "99"; path.write_text(json.dumps(wrong))
        self.assert_invalid("rows")
        path.write_text(json.dumps(original + ["--trace"]))
        self.assert_invalid("duplicate")

    def test_sidecar_fail_mode_and_duplicate_field_rejected(self):
        path = self.wrapper / "application/execution.txt"; original = path.read_text()
        path.write_text(original.replace("status=EXECUTION_COMPLETE", "status=FAIL")); self.assert_invalid("status")
        path.write_text(original + "rows=2\n"); self.assert_invalid("duplicate")

    def test_raw_duplicate_missing_warmup_or_zero_measurement_rejected(self):
        path = self.wrapper / "application/raw_runs.csv"
        original = path.read_text()
        mutate_csv(path, lambda rows: rows[:2] + [rows[1]]); self.assert_invalid("iteration")
        path.write_text(original); mutate_csv(path, lambda rows: rows[:2]); self.assert_invalid("rows")
        path.write_text(original); mutate_csv(path, lambda rows: [dict(row, warmup="1") for row in rows]); self.assert_invalid("warm-up")
        path.write_text(original); mutate_csv(path, lambda rows: [dict(row, energy_mj="0") for row in rows]); self.assert_invalid("positive")

    def test_raw_gpu_energy_sum_and_gpu_coverage_rejected(self):
        path = self.wrapper / "application/raw_runs.csv"
        original = path.read_text()
        mutate_csv(path, lambda rows: [dict(row, per_gpu_energy_mj="0=90") for row in rows]); self.assert_invalid("sum")
        path.write_text(original); mutate_csv(path, lambda rows: [dict(row, per_gpu_energy_mj="1=100") for row in rows]); self.assert_invalid("GPU set")

    def test_switch_identity_count_timing_and_order_rejected(self):
        path = self.wrapper / "application/switches.csv"; original = path.read_text()
        mutate_csv(path, lambda rows: rows[1:]); self.assert_invalid("switch")
        path.write_text(original); mutate_csv(path, lambda rows: [dict(rows[0], to_mhz="1275")] + rows[1:]); self.assert_invalid("switch")
        path.write_text(original); mutate_csv(path, lambda rows: [dict(rows[0], cost_ms="999")] + rows[1:]); self.assert_invalid("timing")
        path.write_text(original); mutate_csv(path, lambda rows: [rows[1], rows[0]] + rows[2:]); self.assert_invalid("reordered")

    def test_trace_missing_duplicate_foreign_and_overlap_rejected(self):
        path = self.wrapper / "application/task_trace.csv"; original = path.read_text()
        mutate_csv(path, lambda rows: rows[1:]); self.assert_invalid("coverage")
        path.write_text(original); mutate_csv(path, lambda rows: rows + [rows[1]]); self.assert_invalid("duplicate")
        path.write_text(original); mutate_csv(path, lambda rows: [dict(rows[1], kind="unknown")] + rows[1:]); self.assert_invalid("foreign")
        path.write_text(original); mutate_csv(path, lambda rows: [dict(row, start_ms="0", end_ms="0.5") if row["kind"] == "gemm" else row for row in rows]); self.assert_invalid("overlap")

    def test_trace_host_brackets_are_not_exact_alignment(self):
        path = self.wrapper / "application/trace_origins.csv"
        mutate_csv(path, lambda rows: [dict(row, host_begin_ms="-2", host_end_ms="-0.1") for row in rows])
        self.assertEqual(self.result()["status"], "VALID_RUN_EVIDENCE")
        mutate_csv(path, lambda rows: [dict(row, host_begin_ms="0.1", host_end_ms="0.2") for row in rows])
        self.assert_invalid("pre-window")

    def test_trace_that_necessarily_violates_drain_is_rejected(self):
        path = self.wrapper / "application/switches.csv"
        # Preserve reported identities and valid standalone host call timing,
        # but place the first return after its next kernel has already begun.
        mutate_csv(path, lambda rows: [dict(rows[0], start_ms="80", end_ms="80.5")] + rows[1:])
        self.assert_invalid()

    def test_clock_mismatch_reported_without_fake_attainment_pass(self):
        path = self.wrapper / "application/clock_samples.csv"
        mutate_csv(path, lambda rows: [dict(row, observed_mhz="210") for row in rows])
        result = self.result()
        self.assertEqual(result["status"], "VALID_RUN_EVIDENCE", result)
        self.assertTrue(all(row["matching_fraction"] == 0 for row in result["clocks"]["coverage"]))
        self.assertFalse(result["clocks"]["clock_attainment_proven"])

    def test_clock_missing_foreign_nonfinite_and_truncated_coverage_rejected(self):
        path = self.wrapper / "application/clock_samples.csv"; original = path.read_text()
        mutate_csv(path, lambda rows: [row for row in rows if row["iteration"] != "1"]); self.assert_invalid("coverage")
        path.write_text(original); mutate_csv(path, lambda rows: [dict(rows[0], gpu="2")] + rows[1:]); self.assert_invalid("foreign")
        path.write_text(original); mutate_csv(path, lambda rows: [dict(rows[0], start_ms="nan")] + rows[1:]); self.assert_invalid("nonfinite")
        path.write_text(original); mutate_csv(path, lambda rows: [row for row in rows if float(row["start_ms"]) < 10]); self.assert_invalid("minimum")

    def test_memory_identity_workspace_and_reserve_rejected(self):
        path = self.wrapper / "application/memory.csv"; original = path.read_text()
        mutate_csv(path, lambda rows: [dict(rows[0], uuid="other")]); self.assert_invalid("identity")
        path.write_text(original); mutate_csv(path, lambda rows: [dict(rows[0], known_data_bytes="999")]); self.assert_invalid("accounting")
        path.write_text(original); mutate_csv(path, lambda rows: [dict(rows[0], free_after_bytes="1")]); self.assert_invalid("reserve")

    def test_pci_domain_formats_match_and_nvml_capacity_is_not_cuda_capacity(self):
        self.expected["node_gpus"]["0"]["pci_bus"] = "00000000:01:00.0"
        self.expected["node_gpus"]["0"]["memory_total_bytes"] = (16 << 30) + 1024
        self.assertEqual(self.result()["status"], "VALID_RUN_EVIDENCE")
        self.expected["node_gpus"]["0"]["cuda_total_bytes"] = (16 << 30) + 1024
        self.assert_invalid("CUDA capacity")

    def test_changed_plan_structure_and_unsupported_metadata_rejected(self):
        path = self.wrapper / "plan.csv"
        mutate_csv(path, lambda rows: [dict(row, slot="1") for row in rows])
        self.expected["plan_sha256"] = gate.sha(path)
        write_wrapper(self.wrapper.resolve(), self.expected)
        self.assert_invalid("slot")

    def test_verification_zero_energy_allowed_and_outputs_reproducible(self):
        self.wrapper = self.root / "verify"; self.expected = fixture(self.wrapper, verify=True, trace=False, clocks=False, stage="verification")
        result = self.result()
        self.assertEqual(result["status"], "VALID_RUN_EVIDENCE", result)
        self.assertFalse(result["verification"]["independent_full_size_accuracy_proven"])
        path = self.wrapper / "application/samples.csv"
        mutate_csv(path, lambda rows: [dict(row, value="0.009") if row["iteration"] == "2" and row["batch"] == "0" else row for row in rows])
        self.assert_invalid()

    def test_sampling_zero_measurement_cannot_pass(self):
        self.expected["config"]["clock_sample_ms"] = 0
        self.assert_invalid("sampling0")

    def test_timing_requires_tiny_node_and_frozen_clock_policy(self):
        self.wrapper = self.root / "timing"; self.expected = fixture(self.wrapper, trace=False, stage="timing")
        self.assert_invalid("tiny")
        tiny = tiny_gate(self.root / "tiny")
        self.expected["tiny_gate"] = tiny
        result = self.result()
        self.assertEqual(result["status"], "VALID_RUN_EVIDENCE", result)
        self.assertEqual(result["tiny_gate"]["status"], "VALID_TINY_REFERENCE_GATE")
        del self.expected["node_gpus"]
        self.assert_invalid("node")

    def test_tiny_receipt_is_recomputed_not_trusted(self):
        tiny = tiny_gate(self.root / "tiny")
        parent = copy.deepcopy(self.expected)
        result = gate.validate_reference_gate(tiny, parent)
        self.assertEqual(result["status"], "VALID_TINY_REFERENCE_GATE", result)
        output = Path(tiny["wrapper_dir"]) / "application/output_i0_b0.f32"
        output.write_bytes(struct.pack("<4f", *([.01] * 4)))
        # A receipt hash may still be unchanged; actual output must be reread.
        result = gate.validate_reference_gate(tiny, parent)
        self.assertEqual(result["status"], "INVALID_TINY_REFERENCE_GATE", result)

    def test_full_dump_cross_checks_gathered_samples(self):
        self.wrapper = self.root / "dump"; self.expected = fixture(self.wrapper, verify=True, trace=False, dump=True,
                                                                  clocks=False, stage="verification")
        self.assertEqual(self.result()["status"], "VALID_RUN_EVIDENCE")
        path = self.wrapper / "application/samples.csv"
        # A value still within the batch's range must agree with the exact
        # captured element, not merely the min/max and repeated checksum.
        mutate_csv(path, lambda rows: [dict(row, value=str(float(row["value"]) + 1e-6))
                                      if row["batch"] == "0" and row["sample"] == "0" else row for row in rows])
        self.assert_invalid()

    def test_tiny_gate_wrong_k_and_reference_source_fail(self):
        tiny = tiny_gate(self.root / "tiny")
        tiny["expected"]["config"]["dense_steps"] = 3
        result = gate.validate_reference_gate(tiny, self.expected)
        self.assertEqual(result["status"], "INVALID_TINY_REFERENCE_GATE")
        tiny["expected"]["config"]["dense_steps"] = 1; tiny["reference_sha256"] = "0" * 64
        self.assertEqual(gate.validate_reference_gate(tiny, self.expected)["status"], "INVALID_TINY_REFERENCE_GATE")

    def test_trace_equivalence_requires_same_outputs_and_tiny_gate(self):
        left = self.root / "left"; right = self.root / "right"
        le = fixture(left, verify=True, trace=True, clocks=False, stage="verification")
        re = fixture(right, verify=True, trace=False, clocks=False, stage="verification")
        tiny = tiny_gate(self.root / "tiny")
        result = gate.compare_verification_runs(left, le, right, re, tiny)
        self.assertEqual(result["status"], "VERIFIED_OUTPUT_EQUIVALENCE", result)
        bad = copy.deepcopy(tiny); bad["receipt_sha256"] = "0" * 64
        self.assertEqual(gate.compare_verification_runs(left, le, right, re, bad)["status"], "INVALID_OUTPUT_EQUIVALENCE")

    def test_trace_equivalence_cannot_hide_frequency_change(self):
        left, right = self.root / "left", self.root / "right"
        le = fixture(left, verify=True, trace=True, clocks=False, stage="verification")
        re = fixture(right, verify=True, trace=False, clocks=False, stage="verification", static=True)
        tiny = tiny_gate(self.root / "tiny")
        result = gate.compare_verification_runs(left, le, right, re, tiny)
        self.assertEqual(result["status"], "INVALID_OUTPUT_EQUIVALENCE", result)
        self.assertIn("plan differs", " ".join(result["errors"]))
        result = gate.compare_verification_runs(left, le, right, re, tiny, mode="policy")
        self.assertEqual(result["status"], "VERIFIED_OUTPUT_EQUIVALENCE", result)
        self.assertEqual(result["comparison_mode"], "policy")


if __name__ == "__main__":
    unittest.main()
