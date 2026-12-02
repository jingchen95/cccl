#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""E3 common energy estimator, applied identically to BOTH systems: allocated-GPU energy over epoch windows [t0, t1] from
external gpu_monitor.py traces (power_gpu<d>.csv, cumulative NVML counter total_energy_mj).
  B (primary): linear interpolation between counter UPDATE points (first sample at which the stored value changes).
  A (sensitivity): linear interpolation between raw samples (stale repeats included).
The difference A-B is a method-sensitivity figure, NOT a confidence interval or an error bound: neither method recovers the
energy distribution inside one ~100 ms counter period. No extrapolation: a window edge not bracketed by update points is
reported as NOT_BRACKETED and gets no energy.
  usage: common_window_energy.py <monitor_dir> <windows.csv: label,t0_epoch_s,t1_epoch_s> [--out result.csv]"""
import argparse
import csv
import glob
from pathlib import Path


def load(f):
    rows = []
    for r in csv.DictReader(open(f)):
        try:
            rows.append((float(r["timestamp"]), float(r["total_energy_mj"])))
        except (TypeError, ValueError):
            pass
    rows.sort()
    upd = [rows[0]] + [b for a, b in zip(rows, rows[1:]) if b[1] != a[1]]
    return rows, upd


def lin(pts, t):
    for a, b in zip(pts, pts[1:]):
        if a[0] <= t <= b[0]:
            return a[1] + (0.0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0]) * (b[1] - a[1])), 1000 * (b[0] - a[0])
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("monitor_dir", type=Path)
    ap.add_argument("windows", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    traces = {Path(f).stem: load(f) for f in sorted(glob.glob(str(a.monitor_dir / "power_gpu*.csv")))}
    out = []
    for w in csv.DictReader(open(a.windows)):
        t0, t1 = float(w["t0_epoch_s"]), float(w["t1_epoch_s"])
        EA = EB = 0.0
        gap = 0.0
        status = "OK"
        for name, (raw, upd) in traces.items():
            a0, _ = lin(raw, t0); a1, _ = lin(raw, t1)
            b0, g0 = lin(upd, t0); b1, g1 = lin(upd, t1)
            if None in (a0, a1, b0, b1):
                status = f"NOT_BRACKETED:{name}"
                break
            EA += (a1 - a0) / 1000
            EB += (b1 - b0) / 1000
            gap = max(gap, g0, g1)
        out.append({"label": w["label"], "t0_epoch_s": repr(t0), "t1_epoch_s": repr(t1), "duration_ms": repr(1000 * (t1 - t0)),
                    "gpus": len(traces), "status": status,
                    "energy_B_update_points_j": repr(EB) if status == "OK" else "", "energy_A_raw_samples_j": repr(EA) if status == "OK" else "",
                    "A_minus_B_pct_of_B": repr(100 * (EA / EB - 1)) if status == "OK" and EB else "",
                    "max_update_bracket_ms": repr(gap) if status == "OK" else ""})
    if a.out:
        with open(a.out, "w", newline="") as f:
            x = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n"); x.writeheader(); x.writerows(out)
    for r in out:
        print(r["label"], r["status"], r["energy_B_update_points_j"][:9], r["energy_A_raw_samples_j"][:9], r["A_minus_B_pct_of_B"][:6], r["max_update_bracket_ms"][:6])


if __name__ == "__main__":
    main()
