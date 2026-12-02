# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import copy
import csv
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

import run_contract as runner


HERE = Path(__file__).resolve().parent
FAKE = r'''import argparse,json,os,signal,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--plan');p.add_argument('--output');a,_=p.parse_known_args()
out=Path(a.output);out.mkdir()
(out/'fake_argv.json').write_text(json.dumps(__import__('sys').argv[1:]))
ready=os.environ.get('FAKE_READY')
mode=os.environ.get('FAKE_MODE','ok')
if mode=='ignore': signal.signal(signal.SIGTERM,signal.SIG_IGN)
if ready: Path(ready).write_text(str(os.getpid()))
target=os.environ.get('FAKE_MUTATE')
if target: Path(target).write_text('changed by fake child\n')
if mode=='mutate_plan': Path(a.plan).write_text('changed copied plan\n')
if mode=='signal': os.kill(os.getpid(),signal.SIGTERM)
if mode in ('wait','ignore'): time.sleep(30)
raise SystemExit(int(os.environ.get('FAKE_EXIT','0')))
'''


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="boundary_process_test_")
        self.root = Path(self.temporary.name).resolve()
        self.binary = self.root / "fake_binary.py"
        self.binary.write_text(f"#!{sys.executable}\n" + FAKE)
        self.binary.chmod(0o700)
        self.source = self.root / "fake_source.cu"
        self.source.write_text("// SYNTHETIC source; no GPU code\n")
        self.dependency = self.root / "dependency.h"
        self.dependency.write_text("// SYNTHETIC dependency\n")
        self.dependencies = self.root / "dependencies.json"
        runner.dump(self.dependencies, {"status": "SYNTHETIC", "files": {str(self.dependency): runner.sha(self.dependency)}})
        self.build = self.root / "build.json"
        runner.dump(self.build, {"status": "SYNTHETIC"})
        self.binding = self.root / "binding.json"
        self.binding_doc = {"schema_version": 1, "kind": "boundary_runtime_binding", "synthetic": True,
                            "binary": runner.reference(self.binary), "driver_source": runner.reference(self.source),
                            "dependency_manifest": runner.reference(self.dependencies), "build_receipt": runner.reference(self.build), "path_map": {}}
        runner.dump(self.binding, self.binding_doc)
        self.node = self.root / "node.json"
        self.node_doc = {"schema_version": 1, "kind": "boundary_allocated_node", "status": "SYNTHETIC_ALLOCATED_NODE", "synthetic": True,
                         "devices": [{"cuda_index": i, "uuid": f"GPU-00000000-0000-0000-0000-{i:012d}", "pci_bus_id": f"00000000:{i+1:02d}:00.0",
                                      "name": "SYNTHETIC A100", "memory_total_bytes": 40 * 1024**3} for i in range(2)],
                         "environment": {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")}}
        runner.dump(self.node, self.node_doc)
        self.config = {"rows": 64, "nnz_per_row": 4, "features": 8, "batches": 4, "gpus": 2, "slots_per_gpu": 2,
                       "propagation_steps": 2, "dense_steps": 4, "warmup": 1, "repeats": 2, "clock_sample_ms": 0,
                       "trace": True, "verify": True, "dump_full": True, "allow_clocks": False}
        self.plan = self.root / "input.csv"
        with self.plan.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=runner.PLAN_HEADER, lineterminator="\n")
            writer.writeheader()
            for gpu in range(2):
                for batch in range(gpu, 4, 2):
                    for step in range(6):
                        writer.writerow({"task_id": batch * 6 + step, "kind": "spmm" if step < 2 else "gemm", "batch": batch,
                                         "step": step, "slot": gpu * 2 + batch // 2 % 2, "gpu": gpu, "lane": 0,
                                         "region_id": batch * 2 + (step >= 2), "frequency_mhz": 0, "rows": 64, "nnz": 4, "features": 8})
        self.cleanup_binary = self.root / "cleanup.py"
        self.cleanup_marker = self.root / "cleanup_ran.txt"
        self.cleanup_binary.write_text(f"#!{sys.executable}\nfrom pathlib import Path\nimport sys\nPath(sys.argv[1]).write_text('SYNTHETIC cleanup only')\nraise SystemExit(int(sys.argv[2]))\n")
        self.cleanup_binary.chmod(0o700)
        self.contract = self.root / "contract.json"

    def tearDown(self):
        self.temporary.cleanup()

    def write_contract(self, *, environment=None, cleanup_exit=0, stage="verification", config=None, cleanup=True, **extra):
        cleanup_doc = {"argv": [str(self.cleanup_binary), str(self.cleanup_marker), str(cleanup_exit)],
                       "files": [runner.reference(self.cleanup_binary)], "gpu_uuids": [device["uuid"] for device in self.node_doc["devices"]]} if cleanup else None
        doc = runner.make_contract(self.binding, self.node, self.plan, config or self.config, stage=stage, synthetic=True,
                                   environment=environment or {}, cleanup=cleanup_doc, **extra)
        runner.dump(self.contract, doc)
        return doc

    def collect(self, name="run", **kwargs):
        return runner.run_contract(self.contract, runner.sha(self.contract), self.root / name,
                                   allow_synthetic=True, execute=True, **kwargs)

    def test_preview_does_not_create_output_or_invoke_binary(self):
        self.write_contract()
        result = runner.run_contract(self.contract, runner.sha(self.contract), self.root / "unused", allow_synthetic=True)
        self.assertEqual(result["status"], "PREVIEW_ONLY")
        self.assertFalse((self.root / "unused").exists())
        self.assertFalse(self.cleanup_marker.exists())

    def test_synthetic_requires_explicit_flag(self):
        self.write_contract()
        with self.assertRaisesRegex(runner.ContractError, "SYNTHETIC"):
            runner.run_contract(self.contract, runner.sha(self.contract), self.root / "unused")

    def test_exit_zero_preserves_exact_argv_copy_and_pending_status(self):
        self.write_contract()
        result = self.collect()
        out = self.root / "run"
        argv = json.loads((out / "argv.json").read_text())
        self.assertEqual(argv, runner.build_argv(self.config, self.binary, out / "plan.csv", out / "application"))
        self.assertEqual(runner.sha(out / "plan.csv"), runner.sha(self.plan))
        self.assertEqual(result["status"], "SYNTHETIC_PROCESS_COMPLETED_EVIDENCE_PENDING")
        self.assertFalse(result["formal_result"])
        self.assertEqual((out / "exit_code.txt").read_text(), "0\n")
        self.assertEqual(result["cleanup"]["status"], "PASS")
        self.assertTrue(self.cleanup_marker.exists())
        self.assertEqual(result["postflight"], "IDENTITIES_AND_ALLOCATION_MATCH")

    def test_application_failure_not_hidden_by_cleanup_success(self):
        self.write_contract(environment={"FAKE_EXIT": "7"})
        result = self.collect()
        self.assertEqual(result["application_returncode"], 7)
        self.assertEqual(result["wrapper_exit_code"], 7)
        self.assertEqual(result["cleanup"]["exit_code"], 0)
        self.assertEqual((self.root / "run/exit_code.txt").read_text(), "7\n")

    def test_cleanup_failure_preserves_original_failure(self):
        self.write_contract(environment={"FAKE_EXIT": "3"}, cleanup_exit=6)
        result = self.collect()
        self.assertEqual(result["application_returncode"], 3)
        self.assertEqual(result["wrapper_exit_code"], 3)
        self.assertEqual(result["cleanup"]["exit_code"], 6)

    def test_cleanup_failure_turns_zero_exit_into_wrapper_failure(self):
        self.write_contract(cleanup_exit=6)
        result = self.collect()
        self.assertEqual(result["application_returncode"], 0)
        self.assertEqual(result["wrapper_exit_code"], 2)
        self.assertEqual((self.root / "run/exit_code.txt").read_text(), "0\n")
        self.assertEqual(result["status"], "SYNTHETIC_PROCESS_FAILED")

    def test_child_self_signal_has_actual_negative_os_code(self):
        self.write_contract(environment={"FAKE_MODE": "signal"})
        result = self.collect()
        self.assertEqual(result["application_returncode"], -signal.SIGTERM)
        self.assertEqual(result["wrapper_exit_code"], 128 + signal.SIGTERM)
        self.assertTrue(self.cleanup_marker.exists())

    def test_wrapper_forwards_signal_and_runs_cleanup(self):
        ready = self.root / "ready"
        self.write_contract(environment={"FAKE_MODE": "wait", "FAKE_READY": str(ready)})
        process = subprocess.Popen([sys.executable, "-B", str(HERE / "run_contract.py"), str(self.contract),
                                    "--contract-sha256", runner.sha(self.contract), "--output", str(self.root / "run"),
                                    "--allow-synthetic", "--execute"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            deadline = time.monotonic() + 10
            while not ready.exists() and time.monotonic() < deadline and process.poll() is None:
                time.sleep(0.02)
            self.assertTrue(ready.exists())
            process.send_signal(signal.SIGTERM)
            process.communicate(timeout=5)
            self.assertEqual(process.returncode, 128 + signal.SIGTERM)
            result = json.loads((self.root / "run/process_result.json").read_text())
            self.assertEqual(result["interrupted_signal"], signal.SIGTERM)
            self.assertEqual(result["application_returncode"], -signal.SIGTERM)
            self.assertTrue(self.cleanup_marker.exists())
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()

    def test_timeout_terminates_owned_child_then_cleans(self):
        self.write_contract(environment={"FAKE_MODE": "wait"}, timeout_seconds=0.1)
        began = time.monotonic()
        result = self.collect()
        self.assertLess(time.monotonic() - began, 5)
        self.assertTrue(result["timed_out"])
        self.assertEqual(result["application_returncode"], -signal.SIGTERM)
        self.assertEqual(result["wrapper_exit_code"], 128 + signal.SIGTERM)
        self.assertTrue(self.cleanup_marker.exists())

    def test_ignoring_child_is_killed_after_forwarded_signal_grace(self):
        ready = self.root / "ready"
        self.write_contract(environment={"FAKE_MODE": "ignore", "FAKE_READY": str(ready)})
        process = subprocess.Popen([sys.executable, "-B", str(HERE / "run_contract.py"), str(self.contract),
                                    "--contract-sha256", runner.sha(self.contract), "--output", str(self.root / "run"),
                                    "--allow-synthetic", "--execute"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            deadline = time.monotonic() + 10
            while not ready.exists() and time.monotonic() < deadline and process.poll() is None:
                time.sleep(0.02)
            self.assertTrue(ready.exists())
            process.send_signal(signal.SIGTERM)
            process.communicate(timeout=5)
            result = json.loads((self.root / "run/process_result.json").read_text())
            self.assertEqual(result["application_returncode"], -signal.SIGKILL)
            self.assertEqual(result["wrapper_exit_code"], 128 + signal.SIGTERM)
            self.assertTrue(self.cleanup_marker.exists())
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()

    def test_bad_node_never_launches_or_cleans(self):
        self.node_doc["devices"][1]["uuid"] = self.node_doc["devices"][0]["uuid"]
        runner.dump(self.node, self.node_doc)
        self.write_contract()
        result = self.collect()
        self.assertEqual(result["status"], "PREFLIGHT_REJECTED")
        self.assertIsNone(result["application_returncode"])
        self.assertEqual((self.root / "run/exit_code.txt").read_text(), "NOT_LAUNCHED\n")
        self.assertFalse(self.cleanup_marker.exists())
        self.assertFalse((self.root / "run/application").exists())

    def test_wrong_cleanup_gpu_scope_refused_before_launch(self):
        doc = self.write_contract()
        doc["cleanup"]["gpu_uuids"] = ["GPU-foreign"]
        runner.dump(self.contract, doc)
        result = self.collect()
        self.assertEqual(result["wrapper_exit_code"], 2)
        self.assertFalse(self.cleanup_marker.exists())

    def test_changed_binary_source_and_dependency_each_refused(self):
        for name, path in [("binary", self.binary), ("source", self.source), ("dependency", self.dependency)]:
            with self.subTest(name=name):
                before = path.read_bytes()
                self.write_contract()
                path.write_bytes(before + b"\n# changed\n")
                result = self.collect(name)
                self.assertEqual(result["status"], "PREFLIGHT_REJECTED")
                self.assertFalse(self.cleanup_marker.exists())
                path.write_bytes(before)

    def test_postflight_detects_source_mutation_but_still_cleans_original_scope(self):
        self.write_contract(environment={"FAKE_MUTATE": str(self.source)})
        result = self.collect()
        self.assertEqual(result["application_returncode"], 0)
        self.assertEqual(result["postflight"], "FAIL")
        self.assertEqual(result["wrapper_exit_code"], 2)
        self.assertTrue(self.cleanup_marker.exists())

    def test_postflight_detects_executed_plan_mutation(self):
        self.write_contract(environment={"FAKE_MODE": "mutate_plan"})
        result = self.collect()
        self.assertEqual(result["postflight"], "FAIL")
        self.assertEqual(result["wrapper_exit_code"], 2)
        self.assertNotEqual(runner.sha(self.root / "run/plan.csv"), runner.sha(self.plan))

    def test_existing_directory_is_preserved(self):
        self.write_contract()
        out = self.root / "run"
        out.mkdir()
        (out / "old").write_text("preserve")
        with self.assertRaises(FileExistsError):
            self.collect()
        self.assertEqual((out / "old").read_text(), "preserve")
        self.assertFalse((out / "process_result.json").exists())

    def test_plan_shape_and_order_changes_fail_before_binary(self):
        original = self.plan.read_text()
        self.write_contract()
        self.plan.write_text(original.replace(",64,4,8\n", ",65,4,8\n", 1))
        doc = runner.load_json(self.contract)
        doc["plan"] = runner.reference(self.plan)
        runner.dump(self.contract, doc)
        self.assertEqual(self.collect()["status"], "PREFLIGHT_REJECTED")
        self.assertFalse(self.cleanup_marker.exists())
        self.plan.write_text(original)
        lines = original.splitlines()
        lines[1], lines[2] = lines[2], lines[1]
        self.plan.write_text("\n".join(lines) + "\n")
        self.write_contract()
        self.assertEqual(self.collect("reordered")["status"], "PREFLIGHT_REJECTED")

    def test_full_sha_and_duplicate_json_keys_are_required(self):
        self.write_contract()
        with self.assertRaises(runner.ContractError):
            runner.inspect_contract(self.contract, runner.sha(self.contract)[:16], True)
        self.contract.write_text('{"schema_version":1,"schema_version":1}')
        with self.assertRaisesRegex(runner.ContractError, "duplicate JSON key"):
            runner.inspect_contract(self.contract, runner.sha(self.contract), True)

    def test_timing_requires_external_prospective_gate_and_never_formal(self):
        config = dict(self.config, trace=False, verify=False, dump_full=False, clock_sample_ms=10)
        freeze = self.root / "synthetic_freeze.json"
        runner.dump(freeze, {"status": "SYNTHETIC_NOT_FROZEN"})
        self.write_contract(stage="timing", config=config, freeze=runner.reference(freeze))
        result = self.collect()
        self.assertEqual(result["status"], "SYNTHETIC_PREFLIGHT_REJECTED")
        self.assertFalse(self.cleanup_marker.exists())
        result = self.collect("refused", pre_launch_validator=lambda _contract, _invocation: ["not frozen"])
        self.assertNotEqual(result["wrapper_exit_code"], 0)
        result = self.collect("synthetic_only", pre_launch_validator=lambda _contract, _invocation: [])
        self.assertEqual(result["wrapper_exit_code"], 0)
        self.assertFalse(result["formal_result"])

    def test_real_binding_cannot_be_faked_by_changing_label(self):
        self.binding_doc["synthetic"] = False
        runner.dump(self.binding, self.binding_doc)
        with self.assertRaisesRegex(runner.ContractError, "approved driver"):
            runner.check_binding(runner.reference(self.binding), self.root, False)

    def test_explicit_dependency_relocation_checks_original_bytes(self):
        relocated = self.root / "immutable_copy.h"
        relocated.write_bytes(self.dependency.read_bytes())
        self.binding_doc["path_map"] = {str(self.dependency): str(relocated)}
        runner.dump(self.binding, self.binding_doc)
        self.dependency.unlink()
        runner.check_binding(runner.reference(self.binding), self.root, True)
        relocated.write_text("changed")
        with self.assertRaises(runner.ContractError):
            runner.check_binding(runner.reference(self.binding), self.root, True)

    def test_live_scope_checks_scheduler_host_and_expiry(self):
        now = datetime.now(timezone.utc)
        node = {"allocation": {"scheduler": "oar", "job_id": "123", "hostname": socket.gethostname()},
                "valid_from_utc": (now - timedelta(seconds=2)).isoformat(), "valid_until_utc": (now + timedelta(seconds=30)).isoformat()}
        runner.check_live_scope(node, {"OAR_JOB_ID": "123"}, False)
        for mutate in (lambda n: n["allocation"].update(job_id="456"),
                       lambda n: n["allocation"].update(hostname="other-host"),
                       lambda n: n.update(valid_until_utc=(now - timedelta(seconds=1)).isoformat())):
            changed = copy.deepcopy(node)
            mutate(changed)
            with self.assertRaises(runner.ContractError):
                runner.check_live_scope(changed, {"OAR_JOB_ID": "123"}, False)

    def test_real_cleanup_is_restricted_to_allocated_uuids(self):
        fake_named_smi = self.root / "nvidia-smi"
        fake_named_smi.write_text("SYNTHETIC; never executed")
        fake_named_smi.chmod(0o700)
        uuids = [d["uuid"] for d in self.node_doc["devices"]]
        document = {"argv": [str(fake_named_smi), "--id=" + ",".join(uuids), "--reset-gpu-clocks"],
                    "files": [runner.reference(fake_named_smi)], "gpu_uuids": uuids}
        self.assertEqual(runner.cleanup_argv(document, self.root, self.node_doc, False), document["argv"])
        document["argv"][1] = "--id=GPU-foreign"
        with self.assertRaises(runner.ContractError):
            runner.cleanup_argv(document, self.root, self.node_doc, False)

    def test_synthetic_label_cannot_run_an_elf_binary(self):
        self.binary.write_bytes(b"\x7fELF SYNTHETIC_NOT_AN_EXECUTABLE")
        self.binding_doc["binary"] = runner.reference(self.binary)
        runner.dump(self.binding, self.binding_doc)
        self.write_contract()
        result = self.collect()
        self.assertEqual(result["status"], "PREFLIGHT_REJECTED")
        self.assertTrue(any("Python fixtures" in issue for issue in result["issues"]))
        self.assertFalse(self.cleanup_marker.exists())

    def test_malformed_config_and_node_shape_are_clean_rejections(self):
        invalid = dict(self.config, features=True)
        with self.assertRaises(runner.ContractError):
            runner.check_config(invalid)
        self.node_doc["devices"][1]["cuda_index"] = None
        runner.dump(self.node, self.node_doc)
        self.write_contract()
        result = self.collect()
        self.assertEqual(result["status"], "PREFLIGHT_REJECTED")
        self.assertEqual(result["wrapper_exit_code"], 2)

    def test_contract_cannot_forge_scheduler_environment(self):
        different = "fake-job-not-" + os.environ.get("OAR_JOB_ID", "allocated")
        with self.assertRaisesRegex(runner.ContractError, "live allocation"):
            runner.process_environment({"OAR_JOB_ID": different}, True)

    def test_pci_domain_width_alias_cannot_duplicate_one_device(self):
        self.node_doc["devices"][1]["pci_bus_id"] = "0000:01:00.0"
        runner.dump(self.node, self.node_doc)
        self.write_contract()
        result = self.collect()
        self.assertEqual(result["status"], "PREFLIGHT_REJECTED")
        self.assertTrue(any("pci_bus_id" in issue for issue in result["issues"]))

    def test_nonzero_requested_clocks_require_actual_supported_table(self):
        text = self.plan.read_text().replace(",0,64,4,8\n", ",1410,64,4,8\n")
        self.plan.write_text(text)
        config = dict(self.config, allow_clocks=True)
        for device in self.node_doc["devices"]:
            device["supported_graphics_clocks_mhz"] = [1005]
            device["supported_clocks_memory_mhz"] = 1215
            device["observed_memory_mhz"] = 1215
        runner.dump(self.node, self.node_doc)
        self.write_contract(config=config)
        result = self.collect()
        self.assertEqual(result["status"], "PREFLIGHT_REJECTED")
        self.assertTrue(any("unsupported requested" in issue for issue in result["issues"]))
        self.assertFalse(self.cleanup_marker.exists())
        for device in self.node_doc["devices"]:
            device["supported_graphics_clocks_mhz"].append(1410)
        runner.dump(self.node, self.node_doc)
        self.write_contract(config=config)
        self.assertEqual(self.collect("supported")["wrapper_exit_code"], 0)

    def test_explicit_approved_compile_identity_is_hash_bound(self):
        approved = self.root / "approved.json"
        document = {"schema_version": 1, "kind": "boundary_approved_runtime",
                    "status": "APPROVED_COMPILE_IDENTITY_NOT_GPU_VALIDATED",
                    "source_sha256": runner.DRIVER_SOURCE_SHA256, "binary_sha256": runner.DRIVER_BINARY_SHA256,
                    "frontend_receipt_sha256": runner.FRONTEND_RECEIPT_SHA256,
                    "dependency_manifest_sha256": runner.DEPENDENCY_MANIFEST_SHA256, "dependency_count": 1088}
        runner.dump(approved, document)
        binding = {"approved_runtime": runner.reference(approved)}
        self.assertEqual(runner.approved_identity(binding, self.root)["binary_sha256"], runner.DRIVER_BINARY_SHA256)
        document["dependency_count"] = 0
        runner.dump(approved, document)
        with self.assertRaisesRegex(runner.ContractError, "changed file"):
            runner.approved_identity(binding, self.root)
        binding["approved_runtime"] = runner.reference(approved)
        with self.assertRaisesRegex(runner.ContractError, "dependency_count"):
            runner.approved_identity(binding, self.root)

    def test_completed_process_does_not_need_original_timeout_budget_again(self):
        node = {"valid_until_utc": (datetime.now(timezone.utc) + timedelta(seconds=10)).isoformat()}
        document = {"timeout_seconds": 90}
        with self.assertRaisesRegex(runner.ContractError, "fit the current allocation"):
            runner.check_timeout(document, node, False)
        runner.check_timeout(document, node, False, require_timeout_fit=False)
        with self.assertRaisesRegex(runner.ContractError, "timeout is required"):
            runner.check_timeout({}, node, False, require_timeout_fit=False)


if __name__ == "__main__":
    unittest.main()
