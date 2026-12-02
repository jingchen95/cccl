#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Per-kind calibration of the QR operator curves against the executor, from a ONE-TASK-PER-REGION replay (heft1_k4_fmax,
every region = one task): region_runs.csv gives execution_ms per region and replay, task_regions.csv + logical_tasks.csv map
regions to task symbols. For every QR kind (GEQRT, UNMQR, TSQRT, TSMQR) the median measured ms over tasks and measured replays
is compared with the curve at the plan's clock (f_max); factor = measured / curve. The factor carries everything the
executor's task contains beyond the profiled operator at this size (copy_upper in TSQRT, per-task graph allocations of
workspaces and the TSMQR scratch, inline-capture effects); it scales time and energy alike (same power), like the TRSM
factor of the Cholesky campaigns. Warm-up replays are excluded. Output: calibration.json with factors, counts and the
measured/curve medians; a kind with fewer than --min-samples tasks keeps factor 1 (reported).
  usage: calibrate_qr.py RUN_DIR --platform A100 --plan PLAN_CSV --tile 4096 [--out calibration.json]
"""
import argparse
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "region_scheduler_sim"
sys.path.insert(0, str(SIM))
import platforms  # noqa: E402

KINDS_BY_FACTORIZATION = {"qr": ("GEQRT", "UNMQR", "TSQRT", "TSMQR"), "cholesky": ("POTRF", "TRSM", "SYRK", "GEMM")}  # 2026-11-02: Cholesky chain


def kv(path):
    return dict(l.rstrip("\n").split("=", 1) for l in open(path) if "=" in l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--platform", required=True)
    ap.add_argument("--plan", type=Path, required=True, help="the one-task-per-region plan replayed (clock per region)")
    ap.add_argument("--tile", type=int, default=4096)
    ap.add_argument("--min-samples", type=int, default=4)
    ap.add_argument("--factorization", choices=sorted(KINDS_BY_FACTORIZATION), default="qr")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    p = platforms.platform(a.platform, "drain", 15.0)
    summary = kv(a.run / "summary.txt")
    if summary.get("status") != "PASS":
        sys.exit("STOP: calibration run did not pass")
    symbol = {int(r["task_id"]): r["symbol"] for r in csv.DictReader(open(a.run / "logical_tasks.csv"))}
    region_of = defaultdict(list)
    for r in csv.DictReader(open(a.run / "task_regions.csv")):
        region_of[int(r["region_id"])].append(int(r["task_id"]))
    multi = [rid for rid, ts in region_of.items() if len(ts) != 1]
    if multi:
        sys.exit(f"STOP: {len(multi)} regions hold more than one task; calibration needs one task per region")
    clock_of = {}
    for r in csv.DictReader(l for l in open(a.plan) if not l.startswith("#")):
        clock_of[int(r["region_id"])] = int(float(r["frequency_mhz"])) or p.f_max
    warm = int(summary.get("warmup_iterations", "1"))
    samples = defaultdict(list)
    for r in csv.DictReader(open(a.run / "region_runs.csv")):
        if int(r["iteration"]) < warm:
            continue
        rid = int(r["region_id"])
        sym = symbol[region_of[rid][0]]
        kind = sym.split("_")[0]
        if kind in KINDS_BY_FACTORIZATION[a.factorization]:
            samples[(kind, clock_of.get(rid, p.f_max))].append(float(r["execution_ms"]))
    out = {"source": str(a.run), "binary_sha256": None, "plan": a.plan.name, "measured_iterations": summary.get("measured_iterations"), "kinds": {}}
    env = a.run.parent.parent / "environment.txt"
    if env.exists():
        out["binary_sha256"] = kv(env).get("binary_sha256")
    for (kind, f), v in sorted(samples.items()):
        name = f"{kind}_{a.tile}"
        if name not in p.curves:
            sys.exit(f"STOP: no curve {name} on {p.name}")
        curve_ms = p.curves[name].time_ms(f)
        med = st.median(v)
        factor = med / curve_ms if len(v) >= a.min_samples else 1.0
        out["kinds"][name] = {"clock_mhz": f, "n": len(v), "measured_median_ms": med, "measured_p90_ms": sorted(v)[int(0.9 * (len(v) - 1))],
                              "curve_ms": curve_ms, "factor": factor, "applied": len(v) >= a.min_samples}
        print(f"  {name:12s} @{f} MHz n={len(v):4d} measured {med:8.2f} ms (p90 {out['kinds'][name]['measured_p90_ms']:8.2f}) curve {curve_ms:8.2f} -> factor {factor:.3f}{'' if len(v) >= a.min_samples else ' (not applied: too few samples)'}")
    path = a.out or (a.run / "calibration.json")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"calibration written: {path}")


if __name__ == "__main__":
    main()
