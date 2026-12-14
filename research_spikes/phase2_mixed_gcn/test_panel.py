# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Local-only fixtures. Never invoke CUDA, nvidia-smi, or a scheduler."""

import csv
import itertools
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build
import campaign
import panel
import reference
import workloads


def direct(n, d, f, b):
    # Literal layer order and row-major products, no periodicity shortcuts.
    h = [0.01 * ((i * 17 + 11 + b * 7919) % 251) / 251 for i in range(n * f)]
    w = [0.002 * ((i * 17 + 11) % 251) / 251 for i in range(f * f)]
    for _ in range(3):
        t = [
            sum(h[((r * 131 + j * 8191) % n) * f + c] / (j + 1) for j in range(d))
            for r in range(n)
            for c in range(f)
        ]
        h = [
            sum(t[r * f + k] * w[k * f + c] for k in range(f))
            for r in range(n)
            for c in range(f)
        ]
    return h


def synthetic_samples(folder, work):
    with (
        (folder / "checksums.csv").open("w") as a,
        (folder / "samples.csv").open("w") as b,
    ):
        sums = csv.writer(a)
        samples = csv.writer(b)
        sums.writerow(["plan", "repeat", "batch", "rows", "sum", "sum_of_squares"])
        samples.writerow(
            ["plan", "repeat", "batch", "rows", "index", "row", "feature", "value"]
        )
        for i in range(2):
            for batch, (n, d) in enumerate(work["shapes"]):
                h = direct(n, d, 4, batch)
                sums.writerow(["fixture", i, batch, n, sum(h), sum(x * x for x in h)])
                for j in range(64):
                    samples.writerow(
                        ["fixture", i, batch, n, j, (j // 4) % n, j % 4, h[j % len(h)]]
                    )


class PanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "test"
        cls.sha = panel.prepare(panel.fixture(), cls.root)
        cls.data = campaign.load(cls.root, cls.sha)
        cls.specs = list(campaign.specs(cls.data, cls.root))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_driver_patch(self):
        dest = self.root / "stage"
        build.stage(dest)
        code = (dest / "mixed.cu").read_text()
        self.assertIn("o.features, rows_b, o.features, &alpha", code)
        self.assertIn(
            "sw.data_handle(), o.features, sti.data_handle(), o.features", code
        )
        self.assertIn("st.work.at(k)", code)
        self.assertIn("row) * features + feature", code)
        self.assertEqual(panel.digest(panel.BASE.read_bytes()), build.BASE_SHA)

    def test_task_shapes_and_reset(self):
        dag = workloads.gcn_mixed()
        work = panel.workload("mixed")
        self.assertEqual(len(dag.tasks), work["operator_tasks"])
        for task in dag.tasks:
            n, d = work["shapes"][task.group[0]]
            # The existing model marks slot capacity, while the operator kind encodes the active rows.
            self.assertEqual(
                task.out_bytes, max(r for r, _ in work["shapes"]) * 256 * 4
            )
            self.assertIn(f"{n // 1048576}m_", task.kind)
            if task.kind.startswith("spmm"):
                self.assertIn(f"_d{d}_", task.kind)
        for stage, name, args, _, work, r, _, _ in self.specs:
            self.assertIn("batch-reset", args)
            self.assertNotIn("--trace", args)
            if stage != "verify":
                continue
            uses = [0] * 8
            for row in panel.contract.read_csv(self.root / "plans" / (name + ".csv")):
                batch = int(row["batch"])
                g = int(row["gpu"])
                slot = int(row["slot"])
                self.assertEqual((g, g), (slot // 2, r["mapping"][batch]))
                self.assertEqual(
                    (int(row["rows"]), int(row["nnz"])), work["shapes"][batch]
                )
                self.assertEqual(int(row["frequency_mhz"]), r["mhz"][g])
                uses[slot] += 1
            self.assertGreater(min(uses), 6)

    def test_all_tiny_outputs_two_forwards(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for cohort in ("mixed", "equal"):
                work = panel.workload(cohort, True)
                synthetic_samples(folder, work)
                reference.verify(folder, work, "fixture", 2)
                path = folder / "samples.csv"
                rows = path.read_text().splitlines()
                for bad in (
                    rows[:-1],
                    rows + [rows[-1]],
                    rows[:-1] + [rows[-1].rsplit(",", 1)[0] + ",nan"],
                    rows[:-1]
                    + [rows[-1].rsplit(",", 1)[0] + "," + rows[-129].split(",")[-1]],
                ):
                    path.write_text("\n".join(bad) + "\n")
                    with self.assertRaises((ValueError, KeyError)):
                        reference.verify(folder, work, "fixture", 2)

    def test_full_size_batch_identity(self):
        for cohort in ("mixed", "equal"):
            signatures = []
            for b, (n, d) in enumerate(panel.workload(cohort)["shapes"]):
                total, values = reference.expected(n, d, 256, b)
                self.assertTrue(math.isfinite(total) and total > 0)
                signature = [x for _, _, x in values]
                self.assertTrue(all(math.isfinite(x) and x > 0 for x in signature))
                for other in signatures:
                    # Even allowing both sides their tolerance, swapping outputs cannot pass.
                    self.assertTrue(
                        any(
                            abs(x - y) > 3e-5 * (x + y) + 2e-12
                            for x, y in zip(signature, other)
                        )
                    )
                signatures.append(signature)

    def test_indexed_oracle(self):
        for n, d, f, b in ((32, 4, 8, 1), (512, 16, 5, 63)):
            full = direct(n, d, f, b)
            total, samples = reference.expected(n, d, f, b)
            self.assertTrue(math.isclose(total, sum(full), rel_tol=1e-12))
            for r, c, x in samples:
                self.assertTrue(math.isclose(x, full[r * f + c], rel_tol=1e-12))

    def test_common_menu_and_five_blocks(self):
        sampled = set()
        for p in self.data["panels"].values():
            menu = {}
            for r in p["rows"]:
                menu.setdefault(r["mapping_sha256"], set()).add(tuple(r["mhz"]))
                if r["sampled"]:
                    sampled.add(r["id"])
            self.assertTrue(all(v == next(iter(menu.values())) for v in menu.values()))
            self.assertTrue({(f,) * 4 for f in panel.GRID} <= next(iter(menu.values())))
            for picks in p["picks"].values():
                self.assertTrue(set(picks.values()) - {None} <= sampled)
        self.assertEqual(len(self.data["orders"]), 5)
        for order in self.data["orders"]:
            self.assertEqual(sorted(order), sorted(sampled))

    def test_labels_and_capacity(self):
        self.assertEqual(panel.canonical([3, 1, 2, 0] * 3)[0], tuple(range(4)) * 3)
        with self.assertRaises(ValueError):
            panel.canonical([0, 1, 2, 3])

    def test_sensitivity_vs_enumeration(self):
        grid = (15, 30, 45)
        cost = [
            {f: ((i + 1) * 45 / f, (i + 1) * (700 + f * 10)) for f in grid}
            for i in range(8)
        ]
        mapping = tuple(range(4)) * 2
        limits = {"a": 12, "b": 25}
        candidates = panel.static_sensitivity(cost, mapping, limits, grid)
        for d in limits.values():

            def best(vectors):
                return min(
                    e
                    for t, e in (panel.score(cost, mapping, v) for v in vectors)
                    if t <= d
                )

            self.assertEqual(best(candidates), best(itertools.product(grid, repeat=4)))

    def test_corruption_and_dry_run(self):
        with patch("subprocess.run", side_effect=AssertionError):
            campaign.summary(self.data, self.root)
            with self.assertRaises(ValueError):
                campaign.run(self.data, self.root, None, True)
        with self.assertRaises(ValueError):
            campaign.load(self.root, "bad")
        file = self.root / "plans" / "mixed_tiny.csv"
        original = file.read_bytes()
        try:
            file.write_bytes(original + b"\n")
            with self.assertRaises(ValueError):
                list(campaign.specs(self.data, self.root))
        finally:
            file.write_bytes(original)

    def test_profile_rejection(self):
        for k in ("mhz", "cells_ms_mj"):
            data = panel.fixture()
            if k == "mhz":
                data[k] = data[k][1:]
            else:
                data[k][panel.NAMES[1]][2][0] = float("nan")
            with self.assertRaises(ValueError):
                panel.curves(data)

    def test_late_selection_and_strict_competitor(self):
        p = self.data["panels"]["mixed"]
        records = {
            r["id"]: [{"ms": 100, "J": 10}] * 5 for r in p["rows"] if r["sampled"]
        }
        candidate = p["picks"]["1"]["rich"]
        self.assertNotEqual(candidate, p["reference"])
        records[candidate] = [{"ms": 101.00001, "J": 1}] * 5
        static = next(
            r["id"]
            for r in p["rows"]
            if not r["uniform"]
            and r["id"] != candidate
            and "sensitivity" not in r["arms"]
        )
        records[static] = [{"ms": 101, "J": 8}] * 5
        case = campaign.numeric_summary(p, records)["slacks"]["1"]
        self.assertAlmostEqual(case["headroom_percent"], 20)
        self.assertEqual(case["selection"]["rich"]["status"], "late")
        for bad in (records[static][:4], [{"ms": 100, "J": float("inf")}] * 5):
            with self.assertRaises(ValueError):
                campaign.numeric_summary(p, {**records, static: bad})
        del records[static]
        with self.assertRaises(ValueError):
            campaign.numeric_summary(p, records)

    def test_raw_coverage(self):
        spec = next(x for x in self.specs if x[0] == "block1")
        stage, name, _, meta, work, r, _, _ = spec
        folder = self.root / "runs" / stage / name
        folder.mkdir(parents=True)
        devices = {g: f"device{g}" for g in panel.GPUS}
        plan = panel.contract.read_csv(self.root / "plans" / (name + ".csv"))
        slots = {int(x["batch"]): x["slot"] for x in plan}
        side = {
            "schema_version": 1,
            "status": "PASS",
            "plan": name,
            "mode": "measurement",
            "input_mode": "batch-reset",
            "initialization_timing": "inside-window",
            "repeats": 1,
            "warmup": 1,
            "trace": 0,
            "allow_clocks": 1,
            "switch_mode": "drain",
            "samples_per_batch": 64,
            "warmup_outputs_recorded": 0,
            "checksum_gpu_work_in_window": 0,
            "checksum_readback_timing": "absent",
            "shared_home": "gpu",
            "shared_pull_prologue": 1,
            "device_order": ";".join(devices.values()),
            "layout": "row-major-v1",
            "tasks": 384,
            "batch_shapes": ";".join(
                f"{i}:{n}:{d}" for i, (n, d) in enumerate(work["shapes"])
            ),
            "slot_homes": ";".join(f"{i}:{i // 2}" for i in range(8)),
            "batch_slots": ";".join(f"{i}:{slot}" for i, slot in slots.items()),
        }
        side.update(
            {
                k: meta[k]
                for k in (
                    "rows",
                    "features",
                    "slots",
                    "batches",
                    "layers",
                    "nnz_per_row",
                )
            }
        )
        (folder / (name + ".execution.txt")).write_text(
            "".join(f"{k}={v}\n" for k, v in side.items())
        )
        (folder / "switches.csv").write_text("plan,repeat,gpu\n")
        raw = (
            "plan,repeat,gpus,slots,batches,layers,rows,features,time_ms,energy_mj,per_gpu_energy_mj,switches,clocks_end_mhz,gpu_name\n"
            + f"{name},0,4,8,64,3,2097152,256,200,40,0=10;1=10;2=10;3=10,0,1;1;1;1,{panel.D['target']}\n"
        )
        (folder / "raw_runs.csv").write_text(raw)
        polls = "plan,repeat,gpu,uuid,t_ms,mhz\n" + "".join(
            f"{name},0,{g},{devices[g]},{i * 20},{r['mhz'][g]}\n"
            for g in panel.GPUS
            for i in range(10)
        )
        (folder / "residency.csv").write_text(polls)
        self.assertEqual(campaign.valid_runs(folder, spec, devices)[0]["J"], 0.04)
        for original, file, edits in [
            (
                polls,
                "residency.csv",
                [
                    polls.replace("device3", "bad"),
                    polls.replace("device1,0,", "device1,23,"),
                    polls.replace(str(r["mhz"][0]) + "\n", "100\n"),
                    polls.splitlines()[0] + "\n",
                ],
            ),
            (
                raw,
                "raw_runs.csv",
                [
                    raw.replace("3=10", "3=9"),
                    raw.replace(",40,", ",nan,"),
                    raw + raw.splitlines()[-1] + "\n",
                ],
            ),
        ]:
            for bad in edits:
                (folder / file).write_text(bad)
                with self.assertRaises(ValueError):
                    campaign.valid_runs(folder, spec, devices)
            (folder / file).write_text(original)

    def test_payback_unknown(self):
        self.assertEqual(campaign.break_even(None, 2), "UNKNOWN")
        self.assertEqual(campaign.break_even(30, 0), "NO_POSITIVE_SAVING")
        self.assertEqual(campaign.break_even(30, 4), 8)
