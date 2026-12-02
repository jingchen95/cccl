#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Replay-based energy calibration: from planned_gcn_stf result directories, take every unsplit plan
that runs all its tasks at one clock, compare the measured energy with the simulator's prediction from
PROFILED curves (no calibration applied), and write calibration/<platform>.csv (mhz, factor) that
platforms.py loads: operator energy at that clock is scaled by the factor.

usage: calibrate_energy.py --platform A100 RESULT_DIR [RESULT_DIR ...] [--write]
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import platforms
import workloads
from export_plan import plan_rows  # noqa: F401  (format reference)
from model import DEFAULT_CLOCK, Plan, Region
from simulator import simulate

HERE = Path(__file__).resolve().parent


def plan_from_csv(path, dag):
    """Rebuild a Plan (per-task regions, lanes, clocks, splits) from an exported plan CSV."""
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(l for l in f if not l.startswith("#"))]
    k = max(int(r["gpu"]) for r in rows) + 1
    regions, orders, splits = [], [[] for _ in range(k)], [0] * k
    slot_of = {}
    for r in rows:
        g, lane = int(r["gpu"]), int(r["lane"])
        reg = Region(len(regions), [int(r["task_id"])], g, int(r["frequency_mhz"]), lane)
        regions.append(reg)
        orders[g].append(reg.id)
        splits[g] = int(r["lane_sms"])
        if "slot" in r:
            slot_of[int(r["batch"])] = int(r["slot"])
    return Plan(path.stem, k, regions, orders, splits=splits), slot_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("result_dirs", nargs="+", type=Path)
    ap.add_argument("--write", action="store_true", help="write calibration/<platform>.csv")
    ap.add_argument("--layers", type=int, default=3)
    args = ap.parse_args()
    p = platforms.PLATFORMS[args.platform]()
    p.energy_scale = {}  # predictions from the profiled curves
    plain = None
    ratios = defaultdict(list)
    for d in args.result_dirs:
        with open(d / "workers" / "runs" / "raw_runs.csv", newline="") as f:
            runs = list(csv.DictReader(f))
        batches = int(runs[0]["batches"])
        if plain is None:
            plain = workloads.gcn(batches, args.layers)
        meas = defaultdict(list)
        for r in runs:
            meas[r["plan"]].append(float(r["energy_mj"]))
        for plan_path in sorted((d / "plans").glob("*.csv")):
            if plan_path.name == "manifest.csv" or plan_path.stem not in meas:
                continue
            plan, slot_of = plan_from_csv(plan_path, plain)
            clocks = {r.mhz for r in plan.regions}
            if len(clocks) != 1 or any(plan.splits):
                continue
            (mhz,) = clocks
            dag = workloads.gcn_with_slots(plain, slot_of or 4, args.layers)
            pred = simulate(plan, dag, p).energy_mj
            m = st.median(meas[plan_path.stem])
            key = p.f_max if mhz == DEFAULT_CLOCK else mhz
            ratios[key].append(m / pred)
            print(f"{d.name:16s} {plan_path.stem:28s} clock {mhz:5d} k={plan.k} measured {m / 1000:7.1f} J predicted {pred / 1000:7.1f} J ratio {m / pred:.3f}")
    table = {mhz: st.median(v) for mhz, v in sorted(ratios.items())}
    print("\nfactor per clock (median over plans):")
    for mhz, f in table.items():
        print(f"  {mhz:5d} MHz: {f:.3f}  (n={len(ratios[mhz])})")
    if args.write:
        out = HERE / "calibration"
        out.mkdir(exist_ok=True)
        with (out / f"{p.name}.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["mhz", "factor"])
            for mhz, fac in table.items():
                w.writerow([mhz, f"{fac:.4f}"])
        print(f"wrote {out / f'{p.name}.csv'}")


if __name__ == "__main__":
    main()
