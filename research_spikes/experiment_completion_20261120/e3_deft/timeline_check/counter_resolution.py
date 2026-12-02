#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""E3 check B (energy edges): on EXISTING 281793 DEFT monitor traces, compare three estimates of allocated-GPU energy over
[KERNEL_START, KERNEL_START + ELAPSED]:
  A  linear interpolation of the cumulative counter between raw monitor samples (deft_completion_window.py, current method)
  B  linear interpolation between counter UPDATE points only (first sample at which the counter value changes; the counter
     is a staircase that changes every ~100 ms on these L40S, so A treats a flat step as zero power)
  C  trapezoidal integral of the sampled power_w column
and report the counter update spacing. CPU only, existing data, no extrapolation (edges must be bracketed).
  usage: counter_resolution.py <calib_dir>"""
import csv, glob, re, statistics, sys
from pathlib import Path


def load(f):
    rows = []
    for r in csv.DictReader(open(f)):
        try:
            rows.append((float(r["timestamp"]), float(r["total_energy_mj"]), float(r["power_w"])))
        except (ValueError, TypeError):
            pass
    return sorted(rows)


def lin(pts, t):
    for a, b in zip(pts, pts[1:]):
        if a[0] <= t <= b[0]:
            return a[1] + (0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0]) * (b[1] - a[1]))
    raise ValueError("edge not bracketed")


def trap(rows, t0, t1):
    pts = [(t, p) for t, _, p in rows]
    def pw(t):
        for a, b in zip(pts, pts[1:]):
            if a[0] <= t <= b[0]:
                return a[1] + (0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0]) * (b[1] - a[1]))
        raise ValueError
    xs = [t0] + [t for t, _ in pts if t0 < t < t1] + [t1]
    return sum((xs[i + 1] - xs[i]) * (pw(xs[i]) + pw(xs[i + 1])) / 2 for i in range(len(xs) - 1))


print("run,elapsed_ms,E_A_raw_interp_J,E_B_update_points_J,E_C_power_integral_J,B_vs_A_pct,C_vs_B_pct,counter_update_ms_median,counter_update_ms_p95")
for d in sorted(Path(sys.argv[1]).glob("r*_B*")):
    out = (d / "stdout.txt").read_text(errors="replace")
    m1 = re.search(r"KERNEL_START_TIMESTAMP:(\d+)", out); m3 = re.search(r"\[PDPOTRF\] ELAPSED: ([0-9.eE+-]+) ms", out)
    if not (m1 and m3):
        continue
    t0 = int(m1.group(1)) / 1000; el = float(m3.group(1)); t1 = t0 + el / 1000
    EA = EB = EC = 0.0; steps = []
    for f in sorted(glob.glob(str(d / "power_gpu*.csv"))):
        rows = load(f)
        raw = [(t, e) for t, e, _ in rows]
        upd = [raw[0]] + [b for a, b in zip(raw, raw[1:]) if b[1] != a[1]]
        steps += [1000 * (b[0] - a[0]) for a, b in zip(upd, upd[1:]) if t0 - 1 <= a[0] <= t1 + 1]
        EA += (lin(raw, t1) - lin(raw, t0)) / 1000
        EB += (lin(upd, t1) - lin(upd, t0)) / 1000
        EC += trap(rows, t0, t1)
    steps.sort()
    print(f"{d.name},{el:.1f},{EA:.1f},{EB:.1f},{EC:.1f},{100*(EB/EA-1):+.2f},{100*(EC/EB-1):+.2f},{statistics.median(steps):.1f},{steps[int(0.95*len(steps))]:.1f}")
