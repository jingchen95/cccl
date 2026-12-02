# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Actual local wrapper subprocesses emitting synthetic CSV evidence only.

No GPU binary is executed. Shared module test helpers construct clearly marked
synthetic application values and cost tables; they are not measurements.
"""
import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent
for folder in (RUNNER / "process", RUNNER / "evidence", RUNNER / "freeze"):
    sys.path.insert(0, str(folder))

import run_contract as process
import validate_evidence as evidence
from costs import Blocked
from draft import build_draft


def load_helper(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evidence_fixture = load_helper("integration_evidence_fixture", RUNNER / "evidence/test_validate_evidence.py")
cost_fixture = load_helper("integration_cost_fixture", RUNNER / "freeze/test_contract.py")


# This executable is created only in a temporary CPU fixture directory. It
# validates the received CLI against the fixture, copies only the synthetic
# application subtree, and lets the real process wrapper create all its records.
EMITTER = r'''import sys
sys.dont_write_bytecode = True
import argparse,csv,importlib.util,json,os,shutil,tempfile
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--plan', required=True);p.add_argument('--output', required=True)
numbers=('propagation_steps','dense_steps','rows','nnz_per_row','features','batches','gpus','slots_per_gpu','warmup','repeats','clock_sample_ms')
for key in numbers:p.add_argument('--'+key.replace('_','-'),type=int,required=True)
for key in ('trace','verify','dump_full','no_clocks'):p.add_argument('--'+key.replace('_','-'),action='store_true')
args=p.parse_args()
helpers=Path(HELPER_DIR)
sys.path.insert(0,str(helpers))
spec=importlib.util.spec_from_file_location('synthetic_emitter_helper',helpers/'test_validate_evidence.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
with tempfile.TemporaryDirectory(prefix='boundary_emitter_cpu_') as temp:
    base=Path(temp).resolve()/'fixture'
    expected=fixture.fixture(base,verify=args.verify,trace=args.trace,dump=args.dump_full,
                             clocks=not args.no_clocks,stage='verification' if args.verify else 'calibration',gpus=args.gpus)
    actual={key:getattr(args,key) for key in numbers}
    actual.update(trace=args.trace,verify=args.verify,dump_full=args.dump_full,allow_clocks=not args.no_clocks)
    assert expected['config']==actual,'fixture refuses another CLI configuration'
    assert (base/'plan.csv').read_bytes()==Path(args.plan).read_bytes(),'fixture refuses another plan'
    shutil.copytree(base/'application',args.output)
out=Path(args.output)
sidecar=out/'execution.txt'
sidecar.write_text('\n'.join('plan_source='+str(Path(args.plan).resolve()) if line.startswith('plan_source=') else line
                             for line in sidecar.read_text().splitlines())+'\n')
path=out/'memory.csv'
with path.open(newline='') as stream:
    reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
for row in rows:row['uuid']='GPU-'+format(int(row['gpu'])+1,'032x')
with path.open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)
if os.environ.get('INTEGRATION_MUTATE_PLAN')=='1':Path(args.plan).write_text('mutated by synthetic child\n')
raise SystemExit(int(os.environ.get('INTEGRATION_EXIT','0')))
'''


class ProcessEvidenceIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="boundary_integration_cpu_")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        # The helper only prepares input data here. Its artificial wrapper is
        # discarded; all tested run records come from the actual process code.
        prepared = self.base / "prepared"
        prepared_expected = evidence_fixture.fixture(prepared)
        self.config = prepared_expected["config"]
        self.plan = self.base / "input.csv"
        shutil.copyfile(prepared / "plan.csv", self.plan)
        self.binary = self.base / "synthetic_emitter.py"
        self.binary.write_text(f"#!{sys.executable}\nHELPER_DIR={str(RUNNER / 'evidence')!r}\n" + EMITTER)
        self.binary.chmod(0o700)
        self.source = self.base / "synthetic_source.cu"
        self.source.write_text("// SYNTHETIC identity only; no CUDA execution\n")
        self.manifest = self.base / "dependencies.json"
        process.dump(self.manifest, {"files": {str(path): process.sha(path) for path in (
            RUNNER / "evidence/test_validate_evidence.py", RUNNER / "evidence/validate_evidence.py",
            RUNNER.parent / "executor/reference.py")}})
        self.build = self.base / "synthetic_build.json"
        process.dump(self.build, {"status": "SYNTHETIC_NOT_A_GPU_BUILD"})
        self.binding = self.base / "binding.json"
        process.dump(self.binding, {"schema_version": 1, "kind": "boundary_runtime_binding", "synthetic": True,
                                   "binary": process.reference(self.binary), "driver_source": process.reference(self.source),
                                   "dependency_manifest": process.reference(self.manifest), "build_receipt": process.reference(self.build),
                                   "path_map": {}})
        self.node = self.base / "node.json"
        self.devices = [{"cuda_index": 0, "uuid": "GPU-" + format(1, "032x"), "pci_bus_id": "0000:01:00.0",
                         "name": "SYNTHETIC A100", "memory_total_bytes": 16 << 30, "cuda_total_bytes": 16 << 30,
                         "supported_graphics_clocks_mhz": [1005, 1410]}]
        process.dump(self.node, {"schema_version": 1, "kind": "boundary_allocated_node", "status": "SYNTHETIC_ALLOCATED_NODE",
                                "synthetic": True, "devices": self.devices,
                                "environment": {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")}})
        self.contract = self.base / "contract.json"

    def contract_doc(self, environment=None, config=None):
        doc = process.make_contract(self.binding, self.node, self.plan, config or self.config,
                                    stage="calibration", synthetic=True, environment=environment or {}, cleanup=None)
        process.dump(self.contract, doc)
        return doc

    def collect(self, environment=None, config=None):
        self.contract_doc(environment, config)
        wrapper = self.base / "actual_wrapper"
        result = process.run_contract(self.contract, process.sha(self.contract), wrapper,
                                      execute=True, allow_synthetic=True)
        expected = {"stage": "calibration", "synthetic": True, "config": self.config,
                    "contract_sha256": process.sha(self.contract),
                    "binary_path": str(self.binary), "binary_sha256": process.sha(self.binary),
                    "source_path": str(self.source), "source_sha256": process.sha(self.source),
                    "plan_path": str(wrapper / "plan.csv"), "plan_sha256": process.sha(self.plan),
                    "node_gpus": {str(device["cuda_index"]): {"uuid": device["uuid"], "pci_bus": device["pci_bus_id"], "cuda_total_bytes": 16 << 30}
                                  for device in self.devices},
                    "clock_coverage_policy": {"min_samples_per_gpu": 5, "max_gap_ms": 15},
                    "expected_argv": process.build_argv(self.config, self.binary, wrapper / "plan.csv", wrapper / "application")}
        return wrapper, result, expected

    def test_actual_synthetic_process_then_independent_evidence_reader(self):
        wrapper, result, expected = self.collect()
        self.assertEqual(result["status"], "SYNTHETIC_PROCESS_COMPLETED_EVIDENCE_PENDING", result)
        self.assertEqual(json.loads((wrapper / "argv.json").read_text()), expected["expected_argv"])
        self.assertEqual(process.sha(wrapper / "plan.csv"), process.sha(self.plan))
        receipt = evidence.validate_run(wrapper, expected)
        self.assertEqual(receipt["status"], "VALID_RUN_EVIDENCE", receipt)
        self.assertTrue(receipt["synthetic"])
        self.assertFalse(receipt["formal_result"])
        self.assertEqual(receipt["trace"]["spans"], 39)
        self.assertFalse(receipt["clocks"]["clock_attainment_proven"])

    def test_two_visible_gpu_schemas_and_global_slots_cross_all_modules(self):
        prepared = self.base / "prepared_two"
        self.config = evidence_fixture.fixture(prepared, gpus=2)["config"]
        shutil.copyfile(prepared / "plan.csv", self.plan)
        self.devices.append(dict(self.devices[0], cuda_index=1, uuid="GPU-" + format(2, "032x"), pci_bus_id="0000:02:00.0"))
        node = json.loads(self.node.read_text()); node["devices"] = self.devices; process.dump(self.node, node)
        wrapper, result, expected = self.collect()
        self.assertEqual(result["wrapper_exit_code"], 0, result)
        receipt = evidence.validate_run(wrapper, expected)
        self.assertEqual(receipt["status"], "VALID_RUN_EVIDENCE", receipt)
        self.assertEqual(receipt["trace"]["origins"], 6)
        self.assertEqual(set(receipt["memory"]), {0, 1})

    def test_missing_supported_clocks_refused_before_synthetic_launch(self):
        node = json.loads(self.node.read_text()); del node["devices"][0]["supported_graphics_clocks_mhz"]
        process.dump(self.node, node)
        wrapper, result, expected = self.collect()
        self.assertEqual(result["status"], "PREFLIGHT_REJECTED", result)
        self.assertIn("supported graphics-clock", " ".join(result["issues"]))
        self.assertFalse((wrapper / "application").exists())
        self.assertEqual(evidence.validate_run(wrapper, expected)["status"], "INVALID_RUN_EVIDENCE")

    def test_real_wrapper_nonzero_python_child_is_not_valid_evidence(self):
        wrapper, result, expected = self.collect({"INTEGRATION_EXIT": "7"})
        self.assertEqual(result["application_returncode"], 7, result)
        self.assertEqual((wrapper / "exit_code.txt").read_text(), "7\n")
        self.assertTrue((wrapper / "application/raw_runs.csv").exists())
        self.assertEqual(evidence.validate_run(wrapper, expected)["status"], "INVALID_RUN_EVIDENCE")

    def test_copied_plan_mutation_triggers_actual_wrapper_postflight(self):
        wrapper, result, expected = self.collect({"INTEGRATION_MUTATE_PLAN": "1"})
        self.assertEqual(result["application_returncode"], 0, result)
        self.assertEqual(result["postflight"], "FAIL", result)
        self.assertEqual(result["wrapper_exit_code"], 2, result)
        self.assertEqual(evidence.validate_run(wrapper, expected)["status"], "INVALID_RUN_EVIDENCE")

    def test_wrong_config_stops_before_python_fixture_launch(self):
        bad_config = dict(self.config, rows=3)
        wrapper, result, expected = self.collect(config=bad_config)
        self.assertEqual(result["status"], "PREFLIGHT_REJECTED", result)
        self.assertEqual((wrapper / "exit_code.txt").read_text(), "NOT_LAUNCHED\n")
        self.assertFalse((wrapper / "application").exists())
        self.assertEqual(evidence.validate_run(wrapper, expected)["status"], "INVALID_RUN_EVIDENCE")

    def test_bound_source_identity_change_prevents_launch(self):
        self.source.write_text("// changed synthetic source after binding\n")
        wrapper, result, expected = self.collect()
        self.assertEqual(result["status"], "PREFLIGHT_REJECTED", result)
        self.assertFalse((wrapper / "application").exists())
        self.assertEqual(evidence.validate_run(wrapper, expected)["status"], "INVALID_RUN_EVIDENCE")

    def test_postrun_expected_identity_config_and_plan_tampering_rejected(self):
        wrapper, result, expected = self.collect()
        self.assertEqual(result["wrapper_exit_code"], 0, result)
        for role in ("source", "binary", "plan"):
            with self.subTest(role=role):
                wrong = copy.deepcopy(expected); wrong[f"{role}_sha256"] = "0" * 64
                self.assertEqual(evidence.validate_run(wrapper, wrong)["status"], "INVALID_RUN_EVIDENCE")
        wrong = copy.deepcopy(expected); wrong["config"]["repeats"] = 3
        self.assertEqual(evidence.validate_run(wrapper, wrong)["status"], "INVALID_RUN_EVIDENCE")
        copied_plan = wrapper / "plan.csv"
        copied_plan.write_bytes(copied_plan.read_bytes() + b"changed")
        self.assertEqual(evidence.validate_run(wrapper, expected)["status"], "INVALID_RUN_EVIDENCE")


class DraftInterfaceIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="boundary_draft_integration_cpu_")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.fixture = cost_fixture.Fixture(self.base)

    def test_every_exported_synthetic_draft_plan_matches_both_driver_readers(self):
        pool = self.fixture.pool(); output = self.base / "draft"
        document = build_draft(pool, output, allow_synthetic=True)
        self.assertEqual(document["status"], "SYNTHETIC_DRAFT")
        self.assertFalse(document["formal_result"])
        self.assertFalse(document["real_campaign_freeze"])
        shape = self.fixture.shape
        config = {"rows": shape.rows, "nnz_per_row": shape.nnz, "features": shape.features, "batches": shape.batches,
                  "gpus": shape.gpus, "slots_per_gpu": shape.slots_per_gpu, "propagation_steps": shape.k, "dense_steps": shape.m,
                  "warmup": 1, "repeats": 2, "clock_sample_ms": 10, "trace": False, "verify": False,
                  "dump_full": False, "allow_clocks": True}
        self.assertTrue(document["physical_plans"])
        for plan in document["physical_plans"]:
            path = output / plan["file"]
            process.check_plan(path, config)
            tasks, switches, fingerprint = evidence.read_plan(path, config)
            self.assertEqual(len(tasks), shape.batches * (shape.k + shape.m))
            self.assertEqual(fingerprint, document["structure_fingerprint"])
            self.assertEqual(process.sha(path), plan["sha256"])
        self.assertFalse((output / "frozen_predictions.json").exists())

    def test_missing_actual_cost_package_refuses_before_any_draft_output(self):
        pool = self.fixture.pool(); doc = json.loads(pool.read_text())
        doc["cost_package"] = {"path": "missing_actual_components.json", "sha256": "0" * 64}
        pool.write_text(json.dumps(doc)); output = self.base / "refused"
        with self.assertRaises(Blocked):
            build_draft(pool, output)
        self.assertFalse(output.exists())

    def test_missing_bound_raw_cost_file_never_falls_back_to_nominal_predictions(self):
        pool = self.fixture.pool(); output = self.base / "refused_raw"
        self.fixture.files["operator_windows"].unlink()
        with self.assertRaises(Blocked):
            build_draft(pool, output, allow_synthetic=True)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
