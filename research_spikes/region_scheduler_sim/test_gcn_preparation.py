# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU checks of fixed-width GCN shape, profile selection and executor slot/export contracts."""

import contextlib
import csv
import dataclasses
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from export_plan import plan_rows
from gcn_preparation import PREPARATION_STATUS, audit_batch_static
import make_g2_plans
from model import Curve, Platform, Transfer, plan_from_assignment
import platforms
import policies
from simulator import simulate
import workloads


def toy_platform():
    curves = {kind: Curve(kind, {1000: (2.0, 2.0), 2000: (1.0, 3.0)})
              for kind in ("spmm_n2m_d64_f512", "gemm_m2m_k512_n512")}
    platform = Platform("A100", (1000, 2000), 0.1, 0.1, 1, 1, 0, 0, Transfer(0, 100, 0), curves)
    platform.cosched = None
    platform.gcn_profile_provenance = {"profile_set": "test fixture", "old_energy_calibration": "disabled"}
    return platform


def batch_plan(batches=4, layers=2, k=2, slots_per_gpu=1):
    platform = toy_platform()
    plain = workloads.gcn_for_shape(batches, layers, 2097152, 64, 512)
    mapping, orders = policies.user_placement(plain, k)
    dag = workloads.gcn_with_slots(plain, workloads.slot_assignment(plain, mapping, slots_per_gpu), layers)
    plan = policies.plan_with_clocks("fixture", dag, k, mapping, orders, [2000] * k)
    return platform, dag, plan


class ShapeAndExportTest(unittest.TestCase):
    def test_shape_bytes_metadata_and_slot_dependencies_agree(self):
        platform, dag, plan = batch_plan()
        self.assertEqual(dag.gcn_shape["features"], 512)
        self.assertEqual(dag.gcn_shape["nnz_per_row"], 64)
        self.assertTrue(all(task.out_bytes == 4 * (1 << 30) for task in dag.tasks))
        result = simulate(plan, dag, platform)
        exported = plan_rows(plan, dag, result)
        self.assertEqual({row["rows"] for row in exported}, {2097152})
        self.assertEqual({row["nnz"] for row in exported}, {64})
        self.assertEqual({row["features"] for row in exported}, {512})
        audit = audit_batch_static(plan, dag, result, platform, 1)
        self.assertEqual(audit["slot_reuse_edges"], [[3, 8], [7, 12]])
        self.assertEqual(audit["memory"]["three_dense_buffers_per_slot_bytes"], 12 * (1 << 30))
        self.assertFalse(audit["memory"]["capacity_verified"])
        self.assertIsNone(audit["memory"]["workspace_size_bytes"])

    def test_legacy_default_shape_and_csv_columns_are_preserved(self):
        dag = workloads.gcn(2, 1)
        plan = policies.default_plan(dag, 2, toy_platform())
        exported = plan_rows(plan, dag)
        self.assertEqual({task.kind for task in dag.tasks}, {"spmm_n2m_d16_f256", "gemm_m2m_k256_n256"})
        self.assertEqual({row["nnz"] for row in exported}, {16})
        self.assertNotIn("features", exported[0])
        self.assertTrue(all(task.out_bytes == 2 * (1 << 30) for task in dag.tasks))

    def test_shape_mismatch_and_invalid_dimensions_are_rejected(self):
        for kwargs in ({"rows": 100}, {"features": 0}, {"nnz_per_row": -1}, {"layers": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                workloads.gcn_for_shape(**kwargs)
        _, dag, plan = batch_plan()
        dag.tasks[0] = dataclasses.replace(dag.tasks[0], out_bytes=4)
        with self.assertRaisesRegex(ValueError, "declared GCN shape"):
            plan_rows(plan, dag)

    def test_migrating_batch_is_rejected(self):
        platform, dag, _ = batch_plan(batches=2, layers=1)
        mapping = {task.id: task.group[0] for task in dag.tasks}
        mapping[1] = 1
        orders = [[task.id for task in dag.tasks if mapping[task.id] == gpu] for gpu in range(2)]
        plan = policies.plan_with_clocks("migration", dag, 2, mapping, orders, [2000, 2000])
        with self.assertRaisesRegex(ValueError, "migrating"):
            audit_batch_static(plan, dag, SimpleNamespace(task_windows={}, switches=0, time_ms=1, energy_mj=1), platform, 1)

    def test_dynamic_clock_and_missing_slot_edge_are_rejected(self):
        platform, dag, plan = batch_plan(batches=2, k=1)
        mapping = {task.id: 0 for task in dag.tasks}
        dynamic = plan_from_assignment("dynamic", 1, dag, mapping,
                                       {task.id: 1000 if task.id == 0 else 2000 for task in dag.tasks},
                                       [[task.id for task in dag.tasks]])
        with self.assertRaisesRegex(ValueError, "clock changes"):
            audit_batch_static(dynamic, dag, SimpleNamespace(task_windows={}, switches=0, time_ms=1, energy_mj=1), platform, 1)
        dag.preds[4].remove(3)
        with self.assertRaisesRegex(ValueError, "slot-reuse dependency is missing"):
            audit_batch_static(plan, dag, SimpleNamespace(task_windows={}, switches=0, time_ms=1, energy_mj=1), platform, 1)


class ProfileTest(unittest.TestCase):
    def test_all_four_large_sources_and_legacy_models(self):
        for name in platforms.LARGE_GCN_PROFILE_DIRS:
            with self.subTest(platform=name):
                legacy = platforms.platform(name)
                before = dataclasses.asdict(legacy)
                large = platforms.large_gcn_platform(name)
                self.assertEqual(before, dataclasses.asdict(legacy))
                self.assertEqual(before, dataclasses.asdict(platforms.platform(name)))
                self.assertFalse(large.energy_scale)
                self.assertIsNone(large.cosched)
                self.assertEqual(large.max_gpus, 2 if name == "Blackwell" else 4)
                self.assertEqual(len(large.grid), 10)
                for kind in ("spmm_n2m_d64_f512", "gemm_m2m_k512_n512"):
                    self.assertTrue(set(large.grid) <= set(large.curve(kind).points))
                self.assertEqual(len(large.gcn_profile_provenance["files"]), 22)
                # Opt-in large curves leave every pre-existing curve unchanged.
                for kind, curve in legacy.curves.items():
                    if kind not in ("spmm_n2m_d64_f512", "gemm_m2m_k512_n512"):
                        self.assertEqual(curve.points, large.curves[kind].points)

    def test_wrong_shape_fails_before_profile_loading(self):
        with self.assertRaisesRegex(ValueError, "support only"):
            platforms.large_gcn_platform("A100", features=256)

    def test_profile_status_and_configuration_are_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "gnn_shape_headroom/results/lille/shapes_2235593"
            (source / "workers").mkdir(parents=True)
            (source / "status.txt").write_text("FAIL\n")
            (source / "environment.txt").write_text("NVIDIA A100\n")
            with patch.object(platforms, "SPIKES", root):
                with self.assertRaisesRegex(ValueError, "did not pass"):
                    platforms.large_gcn_platform("A100")
                (source / "status.txt").write_text("PASS\n")
                path = source / "workers/spmm_n2m_d64_f512_f1410_gpu0.csv"
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=["record_kind", "configuration", "requested_clock_mhz"])
                    writer.writeheader()
                    writer.writerows({"record_kind": kind, "configuration": "wrong-shape", "requested_clock_mhz": 1410}
                                     for kind in ("latency", "energy"))
                with self.assertRaisesRegex(ValueError, "configuration/clock mismatch"):
                    platforms.large_gcn_platform("A100")


class GeneratorTest(unittest.TestCase):
    def large_args(self, out):
        return ["--out", str(out), "--profile-set", "large", "--candidate-set", "batch-static",
                "--rows", "2097152", "--nnz-per-row", "64", "--features", "512",
                "--batches", "4", "--layers", "2", "--ks", "1", "2", "--inflight", "1",
                "--slacks", "5", "15", "--ref-ms", "100"]

    def test_cli_export_provenance_and_required_executor_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "new"
            with patch.object(platforms, "large_gcn_platform", return_value=toy_platform()), contextlib.redirect_stdout(io.StringIO()):
                make_g2_plans.main(self.large_args(out))
            metadata = json.loads((out / "preparation.json").read_text())
            self.assertEqual(metadata["status"], PREPARATION_STATUS)
            self.assertFalse(metadata["frozen"])
            self.assertFalse(metadata["gpu_verified"])
            self.assertEqual(metadata["reference_ms"], 100)
            self.assertIn("512", metadata["executor_required_args"])
            input_mode = metadata["executor_required_args"].index("--input-mode")
            self.assertEqual(metadata["executor_required_args"][input_mode + 1], "batch-reset")
            self.assertEqual(metadata["input_contract"], {
                "mode": "batch-reset", "initialization_timing": "inside-window",
                "initialization_cost_modelled": False,
            })
            self.assertIn("must agree", metadata["features_contract"])
            self.assertIn("operator-only", metadata["model_scope"])
            self.assertFalse(any("timing runs reuse slot contents" in limitation
                                 for limitation in metadata["limitations"]))
            self.assertTrue(metadata["source_files"])
            with (out / "manifest.csv").open() as stream:
                manifest = list(csv.DictReader(stream))
            self.assertEqual({row["policy"] for row in manifest}, {"default", "heft_fmax", "heft+uniform", "heft+static"})
            for row in manifest:
                if not row["file"]:
                    continue
                with (out / row["file"]).open() as stream:
                    exported = list(csv.DictReader(line for line in stream if not line.startswith("#")))
                self.assertEqual({row["nnz"] for row in exported}, {"64"})
                self.assertEqual({row["features"] for row in exported}, {"512"})
                self.assertEqual({row["lane_sms"] for row in exported}, {"0"})
                self.assertEqual({row["lane"] for row in exported}, {"0"})
                self.assertEqual(int(row["pred_switches"]), 0)

    def test_existing_output_is_rejected_without_touching_files_or_loading_platform(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            sentinel = out / "existing.csv"
            sentinel.write_text("keep me\n")
            with patch.object(platforms, "large_gcn_platform") as loader, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    make_g2_plans.main(self.large_args(out))
                loader.assert_not_called()
            self.assertEqual(sentinel.read_text(), "keep me\n")

    def test_legacy_defaults_and_blackwell_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = make_g2_plans.parse_args(["--out", str(Path(tmp) / "new")])
            self.assertEqual((args.rows, args.nnz_per_row, args.features), (2097152, 16, 256))
            self.assertFalse(args.explicit_shape)
            self.assertEqual(args.ks, [1, 2, 4])
            args = make_g2_plans.parse_args(["--out", str(Path(tmp) / "new"), "--platform", "Blackwell",
                                            "--profile-set", "large", "--candidate-set", "batch-static"])
            self.assertEqual(args.ks, [1, 2])

    def test_incompatible_shapes_or_modes_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            common = ["--out", str(Path(tmp) / "new")]
            for extra in (["--features", "512"], ["--profile-set", "large"],
                          ["--candidate-set", "batch-static"], ["--ref-ms", "nan"],
                          ["--workload", "gcn_mixed", "--features", "256"],
                          ["--platform", "Blackwell", "--profile-set", "large", "--candidate-set", "batch-static", "--ks", "4"]):
                with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    make_g2_plans.parse_args(common + extra)


if __name__ == "__main__":
    unittest.main()
