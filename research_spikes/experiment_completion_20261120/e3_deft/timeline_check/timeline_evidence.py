#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""E3 check B: timeline evidence for the DEFT boundary [KERNEL_START, KERNEL_START + ELAPSED] from EXISTING 281793 logs.
CPU only. For every DEFT run: stamps, ELAPSED, monitor sample spacing and NVML counter update spacing around both edges,
whether the edges are bracketed (no extrapolation), and per-GPU utilisation/power in fixed bins around t1 = START + ELAPSED
and around the native END stamp.
  usage: timeline_evidence.py <calib_dir> [<calib_dir> ...]"""
import csv
import glob
import re
import statistics
import sys
from pathlib import Path


def rows_of(f):
    out = []
    for r in csv.DictReader(open(f)):
        if r.get("total_energy_mj"):
            out.append((float(r["timestamp"]), float(r["total_energy_mj"]), float(r["power_w"]), float(r["gpu_util_pct"]), int(float(r["gpu_freq_mhz"]))))
    return sorted(out)


def bracket(rows, t):
    for a, b in zip(rows, rows[1:]):
        if a[0] <= t <= b[0]:
            return a, b
    return None, None


def counter_step(rows, t, span=1.0):
    """median time between counter VALUE changes within +-span s of t (ms)"""
    sel = [r for r in rows if abs(r[0] - t) <= span]
    ch = [b[0] for a, b in zip(sel, sel[1:]) if b[1] != a[1]]
    return 1000 * statistics.median([y - x for x, y in zip(ch, ch[1:])]) if len(ch) > 2 else float("nan")


def util_in(rows, a, b):
    sel = [r for r in rows if a <= r[0] < b]
    return (max(r[3] for r in sel), statistics.mean(r[2] for r in sel), len(sel)) if sel else (float("nan"), float("nan"), 0)


print("run,gpu,start_s,elapsed_ms,native_wall_ms,end_short_ms,sample_gap_t0_ms,sample_gap_t1_ms,counter_step_ms,"
      "util_max_[t1-100,t1-20],util_max_[t1+20,t1+100],util_max_[t1+100,t1+300],power_mean_[t1-100,t1-20],power_mean_[t1+100,t1+300],freq_at_t1")
for cd in sys.argv[1:]:
    for d in sorted(Path(cd).glob("r*_B*")):
        out = (d / "stdout.txt").read_text(errors="replace")
        m1, m2, m3 = (re.search(p, out) for p in (r"KERNEL_START_TIMESTAMP:(\d+)", r"KERNEL_END_TIMESTAMP:(\d+)", r"\[PDPOTRF\] ELAPSED: ([0-9.eE+-]+) ms"))
        if not (m1 and m2 and m3):
            print(f"{d.name},-,missing stamps"); continue
        s, ew, el = int(m1.group(1)) / 1000, int(m2.group(1)) / 1000, float(m3.group(1))
        t1 = s + el / 1000
        for f in sorted(glob.glob(str(d / "power_gpu*.csv"))):
            rows = rows_of(f)
            a0, b0 = bracket(rows, s); a1, b1 = bracket(rows, t1)
            g0 = 1000 * (b0[0] - a0[0]) if a0 else float("nan"); g1 = 1000 * (b1[0] - a1[0]) if a1 else float("nan")
            u1 = util_in(rows, t1 - 0.100, t1 - 0.020); u2 = util_in(rows, t1 + 0.020, t1 + 0.100); u3 = util_in(rows, t1 + 0.100, t1 + 0.300)
            print(f"{d.name},{Path(f).stem[-1]},{s:.3f},{el:.1f},{1000*(ew-s):.0f},{el-1000*(ew-s):.1f},{g0:.1f},{g1:.1f},{counter_step(rows, t1):.1f},"
                  f"{u1[0]:.0f},{u2[0]:.0f},{u3[0]:.0f},{u1[1]:.0f},{u3[1]:.0f},{a1[4] if a1 else 'nan'}")
