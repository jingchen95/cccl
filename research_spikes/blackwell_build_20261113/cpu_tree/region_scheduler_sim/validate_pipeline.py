#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Simulator check against the measured CUDASTF co-scheduling pipeline (sm_partition_energy
gcn_pipeline_stf): every (mode, split, batches in flight, clock) configuration simulated with the
lane-aware model and compared with the measured medians.

usage: validate_pipeline.py --platform A100 --results ../sm_partition_energy/results/lille/pipe_2232072
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import platforms
from model import DEFAULT_CLOCK, Plan, Region
from simulator import simulate
from workloads import gcn, gcn_with_slots

HERE = Path(__file__).resolve().parent


def plan_for(dag, mode, split, inflight, mhz):
    """gcn_pipeline_stf: tasks in program order (batch-major), K buffer slots; CUDASTF overlaps
    independent batches. In `device` mode one lane; in `split` mode SpMM on lane 0 (S SMs), GEMM on
    lane 1. The slot reuse (batch b+K waits for batch b) is modelled by adding those dependencies."""
    regions, order = [], []
    for t in dag.tasks:
        lane = 0 if (mode == "split" and t.kind.startswith("spmm")) else (1 if mode == "split" else 0)
        r = Region(len(regions), [t.id], 0, mhz if mhz else DEFAULT_CLOCK, lane)
        regions.append(r)
        order.append(r.id)
    return Plan(f"{mode}_{split}_{inflight}_{mhz}", 1, regions, [order], single_graph=True, splits=[split if mode == "split" else 0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="A100")
    ap.add_argument("--results", type=Path, default=HERE.parent / "sm_partition_energy" / "results" / "lille" / "pipe_2232072")
    args = ap.parse_args()
    p = platforms.PLATFORMS[args.platform]()
    p.launch_ms = 0.0
    p.task_overhead_ms = 0.0
    measured = defaultdict(list)
    for path in sorted(args.results.glob("workers/pipeline_gpu*.csv")):
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                key = (r["mode"], int(r["spmm_sms"]), int(r["inflight"]), int(r["mhz"]), int(r["batches"]), int(r["layers"]))
                measured[key].append((float(r["time_ms"]), float(r["energy_mj"])))
    base = gcn(64, 3)
    print(f"{p.name}: measured CUDASTF pipeline vs simulated (same DAG, K-slot dependencies, lanes)")
    print(f"{'mode':7s} {'split':>5s} {'K':>2s} {'clock':>7s} | {'meas ms':>8s} {'sim ms':>8s} {'dT':>6s} | {'meas J':>7s} {'sim J':>7s} {'dE':>6s}")
    errs_t, errs_e = [], []
    for key in sorted(measured, key=lambda k: (k[3], k[0], k[2], -k[1])):
        mode, split, k, mhz, batches, layers = key
        t_m = st.median(v[0] for v in measured[key]); e_m = st.median(v[1] for v in measured[key])
        dag = gcn_with_slots(gcn(batches, layers), k, layers)
        plan = plan_for(dag, mode, split, k, mhz)
        res = simulate(plan, dag, p)
        dt = 100 * (res.time_ms / t_m - 1); de = 100 * (res.energy_mj / e_m - 1)
        errs_t.append(abs(dt)); errs_e.append(abs(de))
        print(f"{mode:7s} {split:5d} {k:2d} {(mhz or 'default'):>7} | {t_m:8.0f} {res.time_ms:8.0f} {dt:+5.1f}% | {e_m / 1000:7.0f} {res.energy_mj / 1000:7.0f} {de:+5.1f}%")
    print(f"MAPE time {st.mean(errs_t):.1f}%  energy {st.mean(errs_e):.1f}%")


if __name__ == "__main__":
    main()
