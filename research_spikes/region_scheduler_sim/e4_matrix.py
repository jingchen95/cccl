#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""E4 cross-workload matrix from the STUDY_E4_*.csv rows: per workload x platform x slack, the
planner's pick (policy, GPU count, energy saving vs stock CUDASTF) and what HEFT+uniform alone gives,
so that "which knob pays where" is one table. usage: e4_matrix.py [--slacks 2 5 10] [--report E4_MATRIX.md]"""

from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHORT = {"heft+uniform": "uniform", "heft+static": "per-GPU static", "heft+dp": "DP islands", "heft+cosched": "SM co-scheduling",
         "heft+cap": "power cap"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slacks", type=float, nargs="+", default=[2, 5, 10])
    ap.add_argument("--report", type=Path, default=HERE / "E4_MATRIX.md")
    ap.add_argument("--files", nargs="*", default=sorted(glob.glob(str(HERE / "STUDY_E4_*.csv"))))
    args = ap.parse_args()
    rows = []
    for f in args.files:
        name = Path(f).stem
        if name.endswith("GCN_MIXED") or name.endswith("GCN_MIXED_H200"):
            continue  # default-deadline variants of the slack test: the heftref files are the ones to read
        with open(f, newline="") as s:
            for r in csv.DictReader(s):
                r["_src"] = name
                rows.append(r)
    keys = sorted({(r["workload"], r["platform"]) for r in rows}, key=lambda k: (k[0], k[1]))
    lines = ["# E4 matrix: planner pick per workload x platform x slack (simulated, calibrated model; energy saving vs stock CUDASTF)", "",
             "| workload | platform | slack | planner pick | k | planner % | uniform % | pick − uniform |", "|---|---|---|---|---|---|---|---|"]
    for wl, plat in keys:
        for s in args.slacks:
            cands = [r for r in rows if r["workload"] == wl and r["platform"] == plat and float(r["slack_pct"]) == s]
            if not cands:
                continue
            pick = max(cands, key=lambda r: float(r["gain_vs_default_pct"]))
            uni = [r for r in cands if r["policy"] == "heft+uniform"]
            u = max(uni, key=lambda r: float(r["gain_vs_default_pct"])) if uni else None
            ug = float(u["gain_vs_default_pct"]) if u else float("nan")
            pg = float(pick["gain_vs_default_pct"])
            short = wl.split(" (")[0].replace("GCN 3 layers x 64 batches of mixed graph sizes", "GCN mixed sizes").replace("GCN 3 layers x 64 batches", "GCN equal sizes")
            lines.append(f"| {short} | {plat} | {s:g}% | {SHORT.get(pick['policy'], pick['policy'])} | {pick['k']} | {pg:+.1f} | {ug:+.1f} | {pg - ug:+.1f} |")
    text = "\n".join(lines)
    print(text)
    args.report.write_text(text + "\n")


if __name__ == "__main__":
    main()
