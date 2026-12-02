#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Process and replay budget of one gated Blackwell Cholesky job (v2) from the generated (not yet admitted) plan sets. Counts are
exact for steps 0-2 of heft / own if every plan is admitted. The same-cut controls (ctl) are generated inside the job after
the calibration: between 0 and (distinct k=2 non-default cuts) x (1 f_max + 3 uniform + 3 static) new plans, before
deduplication against admitted plans. The timing set is only known at the freeze: between the four fixed controls and
4 + 3 budgets x (selected + f_max-on-cut + uniform + static + mean-clock) = 19 physical plans before deduplication. Replay seconds use the generation's
uncalibrated predictions and exclude process start, materialization, input restoration, clock resets and node set-up: they
are a replay-time indication, not a walltime commitment.
  usage: budget.py [--plans DIR]"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign  # noqa: E402

FIXED = ("heft_k2_fmax", "default_k2", "own_k2_fmax", "heft_k1_fmax")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", type=Path, default=Path(__file__).resolve().parent.parent / "plans")
    a = ap.parse_args()
    fam_plans, pred = {}, {}
    for fam in ("heft1",) + campaign.FAMILIES:
        d = a.plans / f"plans_{campaign.PLATFORM.lower()}_{fam}"
        rows = [m for m in csv.DictReader(open(d / "manifest.csv")) if m["file"]]
        fam_plans[fam] = [(m["plan"], campaign.sha(d / m["file"])) for m in rows]
        for m in rows:
            pred[m["plan"]] = float(m["pred_time_ms"]) / 1000
    rows = []  # (step, processes, replays, replay seconds)
    rows.append(("0b reference verify (1 warm-up + 1)", 1, 2, 2 * pred[campaign.REFERENCE]))
    rows.append(("1a calibration verify (1 + 1)", 1, 2, 2 * pred[campaign.CALIBRATION_PLAN]))
    rows.append(("1b calibration replay (1 + 2, no verification)", 1, 3, 3 * pred[campaign.CALIBRATION_PLAN]))
    mat = [n for fam in campaign.FAMILIES for n, _ in fam_plans[fam]]
    rows.append((f"2 materialization, both families (1 + 2 each; {len(mat)} family plans)", len(mat), 3 * len(mat), 3 * sum(pred[n] for n in mat)))
    cuts = set()
    for fam in campaign.FAMILIES:
        d = a.plans / f"plans_{campaign.PLATFORM.lower()}_{fam}"
        for m in csv.DictReader(open(d / "manifest.csv")):
            if m["file"] and int(m["k"]) == 2 and m["policy"] != "default":
                cuts.add(campaign.cut_fingerprint(d / m["file"]))
    ctl_max = len(cuts) * (1 + 2 * len(campaign.SLACKS))
    t_k2 = max(pred[n] for fam in campaign.FAMILIES for n, _ in fam_plans[fam] if not n.endswith("k1_fmax") and not n.startswith("default_k1"))
    rows.append((f"2b materialization of ctl, upper bound: {len(cuts)} cuts x 7 (each ~ the slowest k=2 plan)", ctl_max, 3 * ctl_max, 3 * ctl_max * t_k2))
    lo = list(FIXED)
    hi_n = len(FIXED) + 5 * len(campaign.SLACKS)
    t_lo = sum(pred[n] for n in lo)
    t_hi = t_lo + (hi_n - len(FIXED)) * t_k2
    rows.append((f"4 timing, {campaign.BLOCKS} blocks x (1 + 1), lower: 4 fixed controls", campaign.BLOCKS * len(lo), campaign.BLOCKS * 2 * len(lo), campaign.BLOCKS * 2 * t_lo))
    rows.append((f"4 timing, {campaign.BLOCKS} blocks x (1 + 1), upper: {hi_n} physical plans", campaign.BLOCKS * hi_n, campaign.BLOCKS * 2 * hi_n, campaign.BLOCKS * 2 * t_hi))
    print(f"{'step':78s} {'processes':>9s} {'replays':>8s} {'replay s':>9s}")
    for r in rows:
        print(f"{r[0]:78s} {r[1]:9d} {r[2]:8d} {r[3]:9.0f}")
    base = rows[:4]
    for label, extra in (("lower: no new ctl plan, 4 timed plans", [rows[5]]), ("upper: all ctl bounds, 19 timed plans", [rows[4], rows[6]])):
        tot = base + extra
        print(f"{'TOTAL (' + label + ')':78s} {sum(r[1] for r in tot):9d} {sum(r[2] for r in tot):8d} {sum(r[3] for r in tot):9.0f}"
              f"  (~{sum(r[3] for r in tot) / 3600:.2f} h of predicted replay time; not a walltime)")


if __name__ == "__main__":
    main()
