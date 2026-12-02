#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""CPU topological check of QR plans under the executor's pool-slot rule (planned_cholesky --qr-pool-slots S).

The S shared workspace slots and S shared TSMQR scratch slots of a GPU add write-after-write edges between successive users
of a slot. Rule under test (planned_cholesky.cu, 2026-10-30): slots are handed out per GPU in EXECUTION order, i.e. tasks
sorted by (region id, task id), round-robin. The check rebuilds, for every plan: the QR data edges (from the workload DAG,
matched by symbol), the pool edges, the region graph they induce, and verifies (a) the region graph is acyclic, (b) every pool
edge points forward in its GPU's region order (region(a) < region(b), or the same region with task(a) < task(b)), and (c) the
simulator's assumption holds: pool edges never cross GPUs. --submission-order replays the rejected first rule (slots in task-id
order) to show the cycles it closes (regression of the review finding: heft_k4_fmax region 218 -> region 13).
  usage: qr_pool_check.py PLAN_DIR [PLAN_DIR ...] --input qr_12x12_tile4096 [--slots 4] [--submission-order]
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "region_scheduler_sim"
sys.path.insert(0, str(SIM))
import workloads  # noqa: E402


def pool_edges(rows, slots, submission_order):
    per_gpu = defaultdict(list)
    for r in rows:
        per_gpu[r["gpu"]].append(r)
    edges = []
    for g, lst in per_gpu.items():
        lst = sorted(lst, key=(lambda r: r["task"]) if submission_order else (lambda r: (r["region"], r["task"])))
        last_w, last_s = {}, {}
        nw = ns = 0
        for r in lst:
            sw = nw % slots
            nw += 1
            if sw in last_w:
                edges.append((last_w[sw], r["task"], "work"))
            last_w[sw] = r["task"]
            if r["symbol"].startswith("TSMQR_"):
                ss = ns % slots
                ns += 1
                if ss in last_s:
                    edges.append((last_s[ss], r["task"], "scratch"))
                last_s[ss] = r["task"]
    return edges


def acyclic(nodes, edges):
    indeg = {n: 0 for n in nodes}
    succ = defaultdict(list)
    for a, b in edges:
        if a == b:
            continue
        succ[a].append(b)
        indeg[b] += 1
    ready = [n for n in nodes if indeg[n] == 0]
    seen = 0
    while ready:
        n = ready.pop()
        seen += 1
        for m in succ[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                ready.append(m)
    return seen == len(nodes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--input", required=True)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--submission-order", action="store_true")
    a = ap.parse_args()
    dag = workloads.cholesky(HERE.parent / "cost_calibration" / "inputs" / a.input)
    id_of_label = {t.label: t.id for t in dag.tasks}
    bad = 0
    for d in a.dirs:
        for csv_path in sorted(d.glob("*.csv")):
            if csv_path.name == "manifest.csv":
                continue
            rows = [{"task": int(r["task_id"]), "symbol": r["symbol"], "region": int(r["region_id"]), "gpu": int(r["gpu"])}
                    for r in csv.DictReader(l for l in open(csv_path) if not l.startswith("#"))]
            region_of = {r["task"]: r["region"] for r in rows}
            gpu_of_region = {r["region"]: r["gpu"] for r in rows}
            sym_task = {r["symbol"]: r["task"] for r in rows}
            if set(sym_task) != set(id_of_label):
                print(f"  {csv_path.name}: plan symbols do not match the workload"); bad += 1; continue
            # data edges in plan task ids (plan ids = submission order; the workload's ids are the same program order)
            data = [(sym_task[dag.by_id[p].label], sym_task[t.label]) for t in dag.tasks for p in dag.preds[t.id]]
            pool = pool_edges(rows, a.slots, a.submission_order)
            backward = [(x, y, k) for x, y, k in pool if region_of[x] > region_of[y] or (region_of[x] == region_of[y] and x > y)]
            cross = [(x, y, k) for x, y, k in pool if gpu_of_region[region_of[x]] != gpu_of_region[region_of[y]]]
            region_edges = {(region_of[x], region_of[y]) for x, y in data if region_of[x] != region_of[y]}
            region_edges |= {(region_of[x], region_of[y]) for x, y, _ in pool if region_of[x] != region_of[y]}
            ok = acyclic(sorted(set(region_of.values())), region_edges)
            task_ok = acyclic([r["task"] for r in rows], data + [(x, y) for x, y, _ in pool])
            cross_region_pool = sum(1 for x, y, _ in pool if region_of[x] != region_of[y])
            status = "OK" if (ok and task_ok and not backward and not cross) else "CYCLE/INVALID"
            if status != "OK":
                bad += 1
            print(f"  {csv_path.name:28s} regions {len(set(region_of.values())):4d} pool edges {len(pool):4d} ({cross_region_pool} cross-region) backward {len(backward):4d} cross-GPU {len(cross)} "
                  f"region graph acyclic {ok} task graph acyclic {task_ok} -> {status}")
    print(f"{'submission-order rule' if a.submission_order else 'execution-order rule'} with {a.slots} slots: {'ALL PLANS OK' if not bad else str(bad) + ' plans invalid'}")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
