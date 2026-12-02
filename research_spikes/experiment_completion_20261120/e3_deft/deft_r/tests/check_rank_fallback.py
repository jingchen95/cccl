#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""DEFT-R CPU check (2026-11-28): is the rank fallback (get_exec_time_by_symbol's global_avg for symbols without a profile)
exercised on the Cholesky DAG, and does its value (0 in the working tree, 1 in commits a9bbd25/bc5043a) change any task's
slack? Re-implements DEFT's rank_down / rank_up / slack = CP - (r_up + r_down) from scheduler.cuh with the min execution
time of the profile (device 0) per kernel type.
  usage: check_rank_fallback.py DAG.dot PROFILE.csv"""
import collections
import csv
import re
import sys
from functools import lru_cache


def main():
    dot, profile = sys.argv[1], sys.argv[2]
    nodes, succ, pred = {}, collections.defaultdict(list), collections.defaultdict(list)
    for line in open(dot):
        m = re.search(r'"NODE_(\d+)"\s*->\s*"NODE_(\d+)"', line)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            succ[a].append(b); pred[b].append(a)
            continue
        m = re.search(r'"NODE_(\d+)"\s*.*?label="([^"\\]+)', line)
        if m:
            nodes[int(m.group(1))] = m.group(2)
    tmin = {}
    for r in csv.reader(open(profile)):
        if r[1] == "0":
            tmin[r[0]] = min(tmin.get(r[0], 1e300), float(r[4]))

    def kind(sym):
        if sym in tmin:
            return sym
        head, _, tail = sym.partition("_")
        return head if tail[:1].isdigit() else sym

    fallback_nodes = collections.Counter(nodes[n] for n in nodes if kind(nodes[n]) not in tmin)
    result = {}
    for fb in (0.0, 1.0):
        w = {n: tmin.get(kind(s), fb) for n, s in nodes.items()}

        @lru_cache(None)
        def down(n):
            return w[n] + max((down(s) for s in succ[n]), default=0.0)

        @lru_cache(None)
        def up(n):
            return max((up(p) + w[p] for p in pred[n]), default=0.0)

        cp = max(down(n) for n in nodes)
        result[fb] = {n: max(0.0, cp - (up(n) + down(n))) for n in nodes if kind(nodes[n]) in tmin}, cp
    s0, cp0 = result[0.0]
    s1, cp1 = result[1.0]
    diff = max(abs(s0[n] - s1[n]) for n in s0)
    zero = sum(1 for n in s0 if s0[n] <= 1e-9)
    print(f"DAG nodes={len(nodes)} profiled={len(s0)} fallback nodes={dict(fallback_nodes)}")
    print(f"critical path: fallback 0 -> {cp0:.3f} ms, fallback 1 -> {cp1:.3f} ms")
    print(f"max |slack(fallback 0) - slack(fallback 1)| over profiled tasks = {diff:.6f} ms")
    print(f"profiled tasks with zero slack (critical) = {zero}; slack quantiles ms: "
          + ", ".join(f"p{q}={sorted(s0.values())[int(q / 100 * (len(s0) - 1))]:.2f}" for q in (10, 25, 50, 75, 90)))
    print("VERDICT: fallback exercised" + (" but slack unchanged" if diff < 1e-9 else f"; slack changes by up to {diff:.3f} ms"))


if __name__ == "__main__":
    main()
