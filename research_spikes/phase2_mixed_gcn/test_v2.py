# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Local synthetic fixtures. No CUDA, NVML, clock requests, or scheduler access."""

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import panel
import v2_build
import v2_panel as design
import v2_run as runner
import v2_stats as stats


def toy():
    # U wins on a. Conditional on the unequal vector b wins.
    return [
        dict(
            id=m + str(i),
            mapping_sha256=m,
            mhz=f,
            uniform=i == 0,
            ms=t,
            J=e,
            shape_loads=[m],
        )
        for m, costs in [("a", [(100, 100), (99, 95)]), ("b", [(102, 105), (98, 92)])]
        for i, ((t, e), f) in enumerate(
            zip(costs, (panel.HIGH, (1200, 1260, 1410, 1410)))
        )
    ]


def observations(rows, n):
    return {
        r["id"]: [dict(block=i, ms=r["ms"], J=r["J"]) for i in range(n)] for r in rows
    }


def profile_rows():
    return [
        dict(
            uuid="x",
            n=n,
            d=d,
            op=op,
            freq=1410,
            rep=i,
            iterations=100,
            total_ms=2000,
            total_mj=400000,
            samples=100,
            matching=91,
        )
        for n, d in panel.SHAPES
        for op in ("gemm", "spmm")
        for i in range(3)
    ]


class Stats(unittest.TestCase):
    def test_strict_decomposition(self):
        result = stats.select(toy(), 100)
        self.assertEqual(result["p_U"]["mapping_sha256"], "a")
        self.assertEqual(result["ids"]["N"], "b1")
        self.assertEqual(result["ids"]["U_at_N"], "a1")
        for key, x in zip(("fixed", "interaction", "total"), (5, 3, 8)):
            self.assertEqual(result["gains"][key], {"J": x, "percent": x})
        self.assertEqual(
            stats.decompose(dict(U=200, N_fixed=190, N=185, nonuniform=185))[
                "interaction"
            ]["percent"],
            2.5,
        )

    def test_tie_rule(self):
        rows = toy()
        rows[2].update(ms=100, J=100)
        self.assertEqual(stats.select(rows[::-1], 100)["ids"]["U"], "a0")
        rows[2].update(ms=99.99)
        self.assertEqual(stats.select(rows, 100)["ids"]["U"], "b0")

    def test_frontiers(self):
        p = stats.opportunity(toy(), "b0", "SIMULATED")
        self.assertAlmostEqual(p["cases"]["eft_0"]["effective_percent"], 2)
        self.assertEqual(p["cases"]["fastest_0"]["deadline_ms"], 100)
        self.assertEqual(len(p["frontiers"]["inclusive"]), 1)
        self.assertEqual(p["frontiers"]["uniform"][0]["id"], "a0")

    def test_clock_first_replaces_seed(self):
        arms = design.staged(toy(), "a", 100)
        self.assertEqual({x["unique_scores"] for x in arms.values()}, {3})
        self.assertEqual(arms["placement_first"]["id"], "a1")
        self.assertEqual(arms["clock_first"]["pivot"], "a1")
        self.assertTrue(arms["clock_first"]["changed_map"])
        self.assertEqual(arms["clock_first"]["id"], "b1")

    def test_negative_late_equivalent_structure(self):
        rows = toy()
        obs = observations(rows, 7)
        ids = stats.select(rows, 100)["ids"]

        def evaluate():
            samples = stats.summarize({"rows": rows}, obs, obs.keys(), 7)
            return stats.evaluate({r["id"]: r for r in samples}, ids, "a0", 0)

        self.assertTrue(evaluate()["interaction_signal"])
        rows[3]["shape_loads"] = ["a"]
        self.assertFalse(evaluate()["interaction_signal"])
        rows[3]["shape_loads"] = ["b"]
        for b in obs["b0"]:
            b.update(ms=99, J=90)
        self.assertFalse(evaluate()["interaction_signal"])
        for b in obs["b1"]:
            b.update(J=103)
        self.assertEqual(evaluate()["gains"]["total"]["percent"], -3)
        for b in obs["b1"][:4]:
            b.update(ms=100.0001, J=70)
        x = evaluate()
        self.assertEqual(x["roles"]["N"]["passes"], 3)
        self.assertEqual(x["roles"]["N"]["p95_ms"], 100.0001)
        self.assertIsNone(x["gains"]["interaction"])
        self.assertIsNone(x["gains"]["total"])
        self.assertFalse(x["interaction_signal"])

    def test_paired_blocks(self):
        a = (10, 20, 30, 40, 50, 60, 70)
        self.assertEqual(stats.intervals(a, tuple(x - 1 for x in a), a)["J"], [1, 1])
        for change in (dict(block=1), dict(J=float("nan")), dict(ms=-1)):
            obs = observations(toy(), 3)
            obs["a0"][0].update(change)
            with self.assertRaises(ValueError):
                stats.summarize({"rows": toy()}, obs, obs.keys(), 3)

    def test_clock_resolution(self):
        series = [
            dict(gpu=g, repeat=0, mhz=1417) for g in panel.GPUS for _ in range(10)
        ]
        with patch.object(runner.contract, "read_csv", return_value=series):
            result = [dict(repeat=0)]
            runner.clocks(Path("."), result, {"mhz": panel.HIGH})
            self.assertEqual(result[0]["residency"], [1] * 4)
            series[0]["mhz"] = 1395
            series[1]["mhz"] = 1395
            with self.assertRaises(ValueError):
                runner.clocks(Path("."), result, {"mhz": panel.HIGH})

    def test_operator_cells(self):
        def read(rows):
            return runner.profile_check(rows, "x", 1410, panel.fixture())

        rows = profile_rows()
        self.assertEqual(len(read(rows)), 6)
        for bad in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                read(bad)
        for change in (
            dict(uuid="y"),
            dict(freq=1395),
            dict(matching=80),
            dict(total_ms=900),
            dict(total_mj=0),
            dict(iterations=99),
            dict(total_ms=float("inf")),
        ):
            with self.assertRaises(ValueError):
                read([dict(rows[0], **change)] + rows[1:])


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "fixture"
        cls.sha = design.prepare(cls.root, panel.fixture())
        cls.data = design.load(cls.root, cls.sha)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_preserved_work_and_menus(self):
        for c, p in self.data["panels"].items():
            self.assertEqual(panel.encode(p["work"]), panel.encode(panel.workload(c)))
            menus = {}
            for r in p["rows"]:
                self.assertTrue(r["sampled"])
                self.assertEqual(set(r["mapping"]), set(range(4)))
                self.assertEqual(len(r["mhz"]), 4)
                menus.setdefault(r["mapping_sha256"], set()).add(tuple(r["mhz"]))
            self.assertTrue(
                all(x == next(iter(menus.values())) for x in menus.values())
            )
            self.assertEqual(
                {v[0] for v in next(iter(menus.values())) if len(set(v)) == 1},
                set(range(480, 1411, 15)),
            )
            for case in p["staged"].values():
                self.assertEqual(
                    {arm["unique_scores"] for arm in case.values()},
                    {p["maps"] + p["vectors"] - 1},
                )
        mixed = self.data["panels"]["mixed"]
        self.assertTrue(any("type_weighted" in r["families"] for r in mixed["rows"]))

    def test_gate_payload(self):
        t = design.ticket(self.data, "gate")
        specs = list(runner.specs(self.data, t, self.root))
        self.assertEqual(len(t["order"][0]), 12)
        self.assertEqual(sum("--profile-check" in x[2] for x in specs), 1)
        self.assertEqual([x[0] for x in specs[:2]], ["tiny"] * 2)
        self.assertTrue(all("--checksum" in x[2] and x[6] == 2 for x in specs[:14]))
        self.assertTrue(all("--checksum" not in x[2] and x[6] == 1 for x in specs[14:]))
        self.assertTrue(all(set(x) == set(t["order"][0]) for x in t["order"]))
        self.assertEqual(len({x[2][x[2].index("--output") + 1] for x in specs}), 50)
        self.assertNotEqual(t["order"][0], self.data["orders"]["discovery"][0][:12])

    def test_gate_rankings(self):
        p = self.data["panels"]["equal"]
        records = observations(
            [r for r in p["rows"] if r["id"] in p["gate"].values()], 3
        )
        result = stats.diagnostic(p, records)
        self.assertTrue(result["diagnostic_only"])
        self.assertEqual(
            len(result["pairs_label_label_predsign_obssign_interval"]["ms"]), 1
        )

    def test_holdout_is_locked(self):
        d = {"freeze": self.sha, "cohorts": {}}
        for c, p in self.data["panels"].items():
            records = observations(p["rows"], 3)
            d["cohorts"][c] = stats.discovery_result(p, records)
            records.pop(p["reference"])
            with self.assertRaises(ValueError):
                stats.discovery_result(p, records)
        ticket = runner.lock_confirmation(self.data, d)
        self.assertEqual(len(ticket["order"]), 7)
        self.assertTrue(
            all(set(order) == set(ticket["order"][0]) for order in ticket["order"])
        )
        self.assertEqual(
            ticket, runner.lock_confirmation(self.data, json.loads(panel.encode(d)))
        )
        for c, p in self.data["panels"].items():
            obs = observations(
                [r for r in p["rows"] if r["id"] in ticket["order"][0]], 7
            )
            case = d["cohorts"][c]["cases"]["eft_1"]
            nominee = case["ids"]["N"]
            for block in obs[nominee]:
                block.update(J=1e7)
            held = stats.confirmation(p, d["cohorts"][c], obs)["held"]["eft_1"]
            self.assertEqual(held["discovery_nominees"]["roles"]["N"]["id"], nominee)
            self.assertEqual(held["frozen_planner"]["roles"]["N"]["id"], nominee)
            obs[nominee].pop()
            with self.assertRaises(ValueError):
                stats.confirmation(p, d["cohorts"][c], obs)

    def test_build_and_identity(self):
        path = self.root / "stage"
        cmd = v2_build.stage(path)
        src = (path / "mixed.cu").read_text()
        self.assertIn("CUBLAS_PEDANTIC_MATH", src)
        self.assertIn(
            "buf.w, f, buf.t.at(0), f, &beta, buf.hout.at(0), f", " ".join(src.split())
        )
        self.assertIn("profile_check(o, gpus.at(0)", src)
        receipt = dict(
            nvcc="test",
            binary="0" * 64,
            identity=design.identity(),
            checkpoint=stats.V["checkpoint"],
            cmd=cmd,
            source=runner.sha(path / "mixed.cu"),
        )
        runner.verify_build(receipt)
        with self.assertRaises(ValueError):
            runner.verify_build(dict(receipt, source="1" * 64))

    def test_stale_freeze_and_approval(self):
        with self.assertRaises(ValueError):
            design.load(self.root, "0" * 64)
        args = SimpleNamespace(
            root=self.root,
            command="execute",
            phase="gate",
            approved_gpu_and_clocks=True,
            approved_ticket=runner.sha(self.root / "gate.json"),
        )
        with patch.object(runner.campaign, "probe", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                runner.run(self.data, args)
        with self.assertRaises(ValueError):
            runner.run(
                self.data, SimpleNamespace(**{**vars(args), "approved_ticket": "wrong"})
            )

    def test_saved_gate_sequence_and_corruption(self):
        # Exercise offline orchestration with a fake build record and replay
        # validator. Raw-app and profile schemas have separate fixture tests.
        receipt_dir = self.root / "runs" / "gate"
        receipt_dir.mkdir(parents=True)
        ticket = design.ticket(self.data, "gate")
        receipt = {
            "ticket": panel.digest(panel.encode(ticket)),
            "build": {"binary": "test"},
            "supported": {str(g): list(panel.GRID) for g in panel.GPUS},
        }
        panel.write(receipt_dir / "receipt.json", receipt)
        log = receipt_dir / "sequence.jsonl"
        with log.open("wb") as stream:
            for _, name, args, _, _, _, _, _ in runner.specs(
                self.data, ticket, self.root
            ):
                folder = self.root / args[args.index("--output") + 1]
                folder.mkdir(parents=True)
                side = folder / (name + ".execution.txt")
                side.write_text("device_order=0;1;2;3\n")
                if "--profile-check" in args:
                    for f in stats.V["profile_mhz"]:
                        table = [dict(r, uuid="0", freq=f) for r in profile_rows()]
                        with (folder / f"profiles_{f}.csv").open("w") as file:
                            writer = csv.DictWriter(file, list(table[0]))
                            writer.writeheader()
                            writer.writerows(table)
                stream.write(
                    panel.encode(
                        dict(
                            args=args,
                            binary="test",
                            exit=0,
                            process_s=1,
                            files={
                                file.name: runner.sha(file) for file in folder.iterdir()
                            },
                        )
                    )
                    + b"\n"
                )
        with (
            patch.object(runner, "verify_build"),
            patch.object(runner, "clocks"),
            patch.object(
                runner.campaign, "valid_runs", return_value=[dict(J=10, ms=5)]
            ),
        ):
            report = runner.analyze(self.data, self.root, ticket)
            self.assertEqual(len(report["profiles"]), 12)
            self.assertEqual(len(report["cohorts"]["mixed"]["observed"]), 10)
            side.write_text("tampered")
            with self.assertRaisesRegex(ValueError, "raw artifacts"):
                runner.analyze(self.data, self.root, ticket)
            log.write_text("")
            with self.assertRaisesRegex(ValueError, "incomplete phase"):
                runner.analyze(self.data, self.root, ticket)

    def test_orders(self):
        data = copy.deepcopy(self.data)
        data["orders"]["gate"][0].reverse()
        self.assertNotEqual(design.ticket(data, "gate")["freeze"], self.sha)


if __name__ == "__main__":
    unittest.main()
