# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
from contextlib import redirect_stdout
from datetime import datetime, timezone
import json
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import node_preflight as node


def probe():
    return {"schema_version": 1, "query_status": "GPU_IDENTITIES_OBSERVED", "devices": [
        {"cuda_index": index, "nvml_index": (index + 3) % 4, "uuid": f"GPU-device-{index}",
         "pci_bus_id": f"00000000:{index + 16:02x}:00.0", "name": "NVIDIA A100-SXM4-40GB",
         "compute_major": 8, "compute_minor": 0, "sm_count": 108, "power_limit_mw": 400000,
         "memory_total_bytes": 40 << 30, "cuda_memory_total_bytes": 39 << 30, "memory_free_bytes": 35 << 30,
         "supported_graphics_clocks_mhz": [480, 1005, 1140, 1410]}
        for index in range(4)],
        "peer_access": [{"src": source, "dst": target, "can_access": 1}
                        for source in range(4) for target in range(4) if source != target]}


class NodeTests(unittest.TestCase):
    def test_cuda_and_nvml_indices_need_not_match(self):
        selected = node.validate_probe(probe(), 2, [1005, 1410])
        self.assertEqual([d["cuda_index"] for d in selected], [0, 1])
        self.assertEqual([d["nvml_index"] for d in selected], [3, 0])
        self.assertEqual([d["uuid"] for d in selected], ["GPU-device-0", "GPU-device-1"])

    def test_missing_duplicate_or_noncontiguous_identity_stops(self):
        for mutation in [lambda p: p["devices"].pop(),
                         lambda p: p["devices"][1].update(cuda_index=0),
                         lambda p: p["devices"][1].update(uuid="GPU-device-0"),
                         lambda p: p["devices"][1].update(pci_bus_id=p["devices"][0]["pci_bus_id"])]:
            p = probe()
            mutation(p)
            with self.assertRaises(ValueError):
                node.validate_probe(p, 4)

    def test_unsupported_frequency_never_snaps(self):
        with self.assertRaisesRegex(ValueError, "unsupported requested clock"):
            node.validate_probe(probe(), 4, [975])
        self.assertEqual(len(node.validate_probe(probe(), 4, [0])), 4)

    def test_wrong_model_or_unit_stops(self):
        for field, value in [("name", "NVIDIA L40S"), ("name", "NVIDIA A100-SXM4-80GB"),
                             ("sm_count", 14), ("cuda_memory_total_bytes", 5 << 30), ("compute_major", 12),
                             ("memory_total_bytes", 40960), ("memory_free_bytes", 41 << 30),
                             ("memory_free_bytes", True), ("cuda_index", True)]:
            p = probe()
            p["devices"][1][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                node.validate_probe(p, 4)

    def test_incomplete_or_incapable_peer_matrix_stops(self):
        p = probe()
        p["peer_access"].pop()
        with self.assertRaises(ValueError):
            node.validate_probe(p, 4)
        p = probe()
        p["peer_access"][0]["can_access"] = 0
        with self.assertRaises(ValueError):
            node.validate_probe(p, 4)

    def test_receipt_records_scope_and_environment_without_claiming_memory_admission(self):
        now = datetime(2026, 11, 12, 21, 0, tzinfo=timezone.utc)
        result = node.make_receipt(probe(), gpus=4, required_clocks=[1410],
                                  environment={"OAR_JOB_ID": "123", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
                                  hostname="chuc-1", valid_for_seconds=1800, now=now)
        self.assertEqual(result["status"], "ALLOCATED_NODE_VERIFIED")
        self.assertEqual(result["allocation"]["job_id"], "123")
        self.assertIn("observed capacity only", result["memory_admission"])
        self.assertFalse(result["clock_changes"])
        self.assertFalse(result["gpu_kernels_executed"])
        self.assertFalse(result["formal_result"])
        self.assertEqual(result["valid_until_utc"], "2026-11-12T21:30:00+00:00")

    def test_no_allocation_or_excess_lifetime_stops(self):
        kwargs = {"gpus": 4, "required_clocks": [], "environment": {}, "hostname": "chuc-1", "valid_for_seconds": 10}
        with self.assertRaises(ValueError):
            node.make_receipt(probe(), **kwargs)
        kwargs["environment"] = {"OAR_JOB_ID": "123"}
        kwargs["valid_for_seconds"] = 36001
        with self.assertRaises(ValueError):
            node.make_receipt(probe(), **kwargs)

    def test_unset_and_explicit_empty_visibility_remain_distinct(self):
        kwargs = {"gpus": 4, "required_clocks": [], "hostname": "fixture", "valid_for_seconds": 60, "synthetic": True}
        absent = node.make_receipt(probe(), environment={}, **kwargs)
        empty = node.make_receipt(probe(), environment={"CUDA_VISIBLE_DEVICES": ""}, **kwargs)
        self.assertIsNone(absent["environment"]["CUDA_VISIBLE_DEVICES"])
        self.assertEqual(empty["environment"]["CUDA_VISIBLE_DEVICES"], "")
        self.assertIsNone(empty["environment"]["CUDA_DEVICE_ORDER"])

    def test_synthetic_receipt_cannot_claim_real_node(self):
        result = node.make_receipt(probe(), gpus=4, required_clocks=[], environment={}, hostname="fixture",
                                   valid_for_seconds=60, synthetic=True)
        self.assertEqual(result["status"], "SYNTHETIC_ALLOCATED_NODE")
        self.assertTrue(result["synthetic"])

    def test_execute_without_allocation_never_invokes_helper(self):
        with tempfile.TemporaryDirectory() as td:
            argv = ["node_preflight.py", "--execute", "--binding", str(Path(td) / "binding.json"),
                    "--output", str(Path(td) / "out.json")]
            with patch.dict(os.environ, {}, clear=True), patch("sys.argv", argv), patch.object(node.subprocess, "run") as run:
                with self.assertRaisesRegex(ValueError, "no active OAR"):
                    node.main()
                run.assert_not_called()

    def test_default_preview_never_invokes_helper(self):
        with patch("sys.argv", ["node_preflight.py"]), patch.object(node.subprocess, "run") as run:
            with redirect_stdout(io.StringIO()):
                node.main()
            run.assert_not_called()

    def test_binding_checks_every_dependency_and_allows_hash_exact_relocation(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            binary = base / "probe"
            binary.write_text("not executable: fixture only")
            source = base / "inspect_node.cpp"
            source.write_bytes(Path(node.__file__).with_name("inspect_node.cpp").read_bytes())
            header = base / "bundled.h"
            header.write_text("immutable original include")
            dependencies = base / "dependencies.json"
            dependencies.write_text(json.dumps({"files": {"/compile-host/header.h": node.sha(header)}}))
            binding = {"kind": "boundary_node_probe_build", "status": "COMPILED_ONLY",
                       "binary": {"path": "probe", "sha256": node.sha(binary)},
                       "source": {"path": "inspect_node.cpp", "sha256": node.sha(source)},
                       "dependency_manifest": {"path": "dependencies.json", "sha256": node.sha(dependencies)},
                       "dependency_paths": {"/compile-host/header.h": "bundled.h"}}
            path = base / "binding.json"
            path.write_text(json.dumps(binding))
            self.assertEqual(node.check_binding(path), binary.resolve())
            header.write_text("changed")
            with self.assertRaisesRegex(ValueError, "dependency changed"):
                node.check_binding(path)

    def test_source_and_binding_tamper_stop(self):
        with tempfile.TemporaryDirectory() as td:
            binding = Path(td) / "binding.json"
            binding.write_text(json.dumps({"kind": "boundary_node_probe_build", "status": "COMPILED_ONLY"}))
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                node.check_binding(binding)


if __name__ == "__main__":
    unittest.main()
