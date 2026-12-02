#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Simulator check against the measured single-GPU GCN sweep (gcn_e2e_dvfs, A100 job 2230858):
simulate every measured configuration (default, uniform, islands, per-batch) with the operator curves
and compare time and energy; then re-run the CRITERIA selection on simulated numbers.

usage: validate_e2e.py [--platform A100] [--results ../gcn_e2e_dvfs/a100_2230858]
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
from workloads import gcn

HERE = Path(__file__).resolve().parent


def single_gpu_plan(dag, mode, fu, fs, fg):
    """Reproduce gcn_pipeline's policies on one GPU: tasks in program order (batch-major)."""
    layers = max(t.group[1] for t in dag.tasks) + 1
    regions, order = [], []

    def add(tasks, mhz):
        r = Region(len(regions), list(tasks), 0, mhz)
        regions.append(r)
        order.append(r.id)

    if mode in ("default", "uniform"):
        add([t.id for t in dag.tasks], DEFAULT_CLOCK if mode == "default" else fu)
    elif mode == "islands":
        for l in range(layers):
            add([t.id for t in dag.tasks if t.group[1] == l and t.kind.startswith("spmm")], fs)
            add([t.id for t in dag.tasks if t.group[1] == l and t.kind.startswith("gemm")], fg)
    else:  # perbatch
        for t in dag.tasks:
            add([t.id], fs if t.kind.startswith("spmm") else fg)
    return Plan(f"{mode}_{fu}_{fs}_{fg}", 1, regions, [order], single_graph=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="A100")
    ap.add_argument("--results", type=Path, default=HERE.parent / "gcn_e2e_dvfs" / "a100_2230858")
    args = ap.parse_args()
    platform = platforms.PLATFORMS[args.platform]()
    platform.launch_ms = 0.0  # gcn_pipeline launches kernels directly, no graphs
    platform.task_overhead_ms = 0.0
    dag = gcn(order="layer_major")  # islands execute layer-major; for uniform the order does not matter on one GPU

    measured = defaultdict(list)
    for path in sorted(args.results.glob("e2e_gpu*.csv")):
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                key = (r["mode"], int(r["uniform_mhz"]), int(r["spmm_mhz"]), int(r["gemm_mhz"]))
                measured[key].append((float(r["time_ms"]), float(r["energy_mj"])))
    rows = []
    for key, vals in sorted(measured.items()):
        t_meas = st.median(v[0] for v in vals)
        e_meas = st.median(v[1] for v in vals)
        plan = single_gpu_plan(dag, *key)
        # steady-state replay: start at the last clock of the plan
        last = plan.regions[plan.orders[0][-1]].mhz
        res = simulate(plan, dag, platform, initial_mhz=[last])
        rows.append({"key": key, "t_meas": t_meas, "e_meas": e_meas, "t_sim": res.time_ms, "e_sim": res.energy_mj,
                     "switches": res.switches})
    for r in rows:
        r["t_err"] = 100 * (r["t_sim"] / r["t_meas"] - 1)
        r["e_err"] = 100 * (r["e_sim"] / r["e_meas"] - 1)
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r["key"][0]].append(r)
    print(f"platform {platform.name}: {len(rows)} measured configurations")
    print(f"{'mode':9s} n   MAPE_T   bias_T   MAPE_E   bias_E")
    for mode, rs in by_mode.items():
        print(f"{mode:9s} {len(rs):2d}  {st.mean(abs(r['t_err']) for r in rs):6.2f}%  {st.mean(r['t_err'] for r in rs):+6.2f}%  "
              f"{st.mean(abs(r['e_err']) for r in rs):6.2f}%  {st.mean(r['e_err'] for r in rs):+6.2f}%")
    print(f"{'all':9s} {len(rows):2d}  {st.mean(abs(r['t_err']) for r in rows):6.2f}%  {st.mean(r['t_err'] for r in rows):+6.2f}%  "
          f"{st.mean(abs(r['e_err']) for r in rows):6.2f}%  {st.mean(r['e_err'] for r in rows):+6.2f}%")

    # Selection on simulated vs measured numbers (CRITERIA rule)
    def best(rs, deadline, field_t, field_e):
        feas = [r for r in rs if r[field_t] <= deadline]
        return min(feas, key=lambda r: r[field_e]) if feas else None

    t_def = {s: next(r[s] for r in rows if r["key"][0] == "default") for s in ("t_meas", "t_sim")}
    print("\nslack | measured: uniform / islands / gain | simulated: uniform / islands / gain | measured gain of the simulated choice")
    for slack in (2, 3, 5, 8, 10, 15):
        out = [f"{slack:>4d}%"]
        for src in ("meas", "sim"):
            d = t_def[f"t_{src}"] * (1 + slack / 100)
            u = best([r for r in rows if r["key"][0] in ("uniform", "default")], d, f"t_{src}", f"e_{src}")
            i = best([r for r in rows if r["key"][0] == "islands"], d, f"t_{src}", f"e_{src}")
            if u and i:
                out.append(f"{u['key'][1]:4d} / {i['key'][2]}-{i['key'][3]} / {100 * (1 - i[f'e_{src}'] / u[f'e_{src}']):+5.1f}%")
            else:
                out.append("   -   ")
            if src == "sim" and u and i:
                d_m = t_def["t_meas"] * (1 + slack / 100)
                miss = "" if i["t_meas"] <= d_m else " (misses measured deadline)"
                out.append(f"{100 * (1 - i['e_meas'] / u['e_meas']):+5.1f}%{miss}")
        print(" | ".join(out))

    out_path = HERE / f"validation_{platform.name}.csv"
    with out_path.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["mode", "uniform_mhz", "spmm_mhz", "gemm_mhz", "t_meas", "e_meas", "t_sim", "e_sim", "t_err_pct", "e_err_pct"])
        for r in rows:
            w.writerow([*r["key"], f"{r['t_meas']:.1f}", f"{r['e_meas']:.0f}", f"{r['t_sim']:.1f}", f"{r['e_sim']:.0f}",
                        f"{r['t_err']:+.2f}", f"{r['e_err']:+.2f}"])
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
