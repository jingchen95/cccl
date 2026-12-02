#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Co-scheduling model check: a single-GPU GCN with SpMM on lane 0 (S SMs) and GEMM on lane 1, batches
pipelined through the two lanes, simulated with the lane-aware simulator and compared with the
measured concurrent pairs (sm_partition_energy, `--op pair`): layer time and energy vs serial.

usage: validate_pair.py [--platform A100|H200]
"""

from __future__ import annotations

import argparse

import coschedule
import platforms
from model import DEFAULT_CLOCK, Plan, Region
from simulator import simulate
from workloads import gcn


def pipeline_plan(dag, split, mhz, batches):
    """Per-batch regions: SpMM(b,l) on lane 0, GEMM(b,l) on lane 1; the lanes' in-order queues give
    the steady-state pipeline (SpMM(b+1,l) overlaps GEMM(b,l))."""
    regions, order = [], []
    for t in dag.tasks:
        lane = 0 if t.kind.startswith("spmm") else 1
        r = Region(len(regions), [t.id], 0, mhz, lane if split else 0)
        regions.append(r)
        order.append(r.id)
    return Plan(f"pipe_s{split}_f{mhz}", 1, regions, [order], single_graph=True, splits=[split])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="A100")
    args = ap.parse_args()
    p = platforms.PLATFORMS[args.platform]()
    p.launch_ms = 0.0
    p.task_overhead_ms = 0.0
    model = p.cosched
    if model is None:
        raise SystemExit("no co-scheduling model")
    batches, layers = 32, 3
    dag = gcn(batches, layers, order="layer_major")
    print(f"{p.name}: measured pairs vs simulated pipeline (per layer = 1 SpMM + 1 GEMM; serial reference = unsplit, same clock)")
    print(f"{'clock':>8s} {'split':>8s} | {'measured t x':>12s} {'measured E x':>12s} | {'simulated t x':>13s} {'simulated E x':>13s} {'capped %':>8s}")
    for (pa, pb, mhz), rows in sorted(kv for kv in model.pairs.items() if kv[0][:2] == ('cusparseSpMM', 'cublasSgemm')):
        serial = simulate(pipeline_plan(dag, 0, mhz, batches), dag, p)
        for sa, sb, slow_a, slow_b, power_w, *_ in sorted(rows, key=lambda r: -r[0]):
            res = simulate(pipeline_plan(dag, sa, mhz, batches), dag, p)
            # measured ratios from the pair rows: layer time = max of the sides, serial = full-device sums
            ca, cb = coschedule._nearest_curve(model, pa, mhz), coschedule._nearest_curve(model, pb, mhz)  # 1020 MHz pair rows, 1005 MHz SM curves
            ta = ca.points[ca.full][0] * slow_a * ca.time_factor(sa)
            tb = cb.points[cb.full][0] * slow_b * cb.time_factor(sb)
            t_serial = ca.points[ca.full][0] + cb.points[cb.full][0]
            e_serial = ca.points[ca.full][0] * ca.points[ca.full][1] + cb.points[cb.full][0] * cb.points[cb.full][1]
            t_layer = max(ta, tb)
            e_layer = power_w * t_layer
            print(f"{(mhz or 'default'):>8} {sa:3d}/{sb:<4d} | {t_layer / t_serial:12.2f} {e_layer / e_serial:12.2f} | "
                  f"{res.time_ms / serial.time_ms:13.2f} {res.energy_mj / serial.energy_mj:13.2f} {100 * res.capped_ms / res.time_ms:7.0f}%")


if __name__ == "__main__":
    main()
