#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Plan export for the multi-GPU executor (planned_gcn_stf): one row per task in simulated start
order with its GPU, lane, region and clock; the GPU's lane-0 SM count on every row.

    task_id,kind,batch,layer,slot,rows,nnz,region_id,gpu,lane,lane_sms,frequency_mhz

`slot` is the executor buffer slot of the batch (dag.slot_of from workloads.gcn_with_slots); rows/nnz
the batch's graph shape (from the kind name; nnz of the batch's SpMM kind).
"""

from __future__ import annotations

import csv
import re


def shape_of_kind(kind):
    """(rows, nnz per row) encoded in the GCN kind names: spmm_n2m_d16_f256 -> (2097152, 16),
    gemm_m1m_k256_n256 -> (1048576, 0)."""
    m = re.search(r"_[nm](\d+)m_", kind)
    rows = int(m.group(1)) * 1048576 if m else 0
    d = re.search(r"_d(\d+)_", kind)
    return rows, int(d.group(1)) if d else 0


def plan_rows(plan, dag, res=None):
    region_of = plan.region_of()
    regions = {r.id: r for r in plan.regions}
    order = sorted(dag.tasks, key=lambda t: (res.task_windows[t.id][2] if res and t.id in res.task_windows else 0.0, t.id))
    nnz_of_batch = {t.group[0]: shape_of_kind(t.kind)[1] for t in dag.tasks if t.kind.startswith("spmm")}
    shape = getattr(dag, "gcn_shape", None)
    rows = []
    for t in order:
        r = regions[region_of[t.id]]
        kind = "spmm" if t.kind.startswith("spmm") else "gemm" if t.kind.startswith("gemm") else t.kind
        slot = getattr(dag, "slot_of", {}).get(t.group[0], t.group[0])
        n_rows, _ = shape_of_kind(t.kind)
        if shape:
            expected = shape["spmm_kind"] if kind == "spmm" else shape["gemm_kind"]
            if t.kind != expected or t.out_bytes != shape["rows"] * shape["features"] * 4:
                raise ValueError(f"task {t.id} does not match the declared GCN shape")
            n_rows = shape["rows"]
        rows.append({"task_id": t.id, "kind": kind, "batch": t.group[0], "layer": t.group[1], "slot": slot, "rows": n_rows,
                     "nnz": shape["nnz_per_row"] if shape else nnz_of_batch.get(t.group[0], 0), "region_id": r.id, "gpu": r.gpu,
                     "lane": r.lane, "lane_sms": plan.split_of(r.gpu), "frequency_mhz": r.mhz})
        if shape:
            # The executor checks this column against the required --features argument.
            rows[-1]["features"] = shape["features"]
    return rows


def write_plan(path, plan, dag, res=None, comments=()):
    rows = plan_rows(plan, dag, res)
    with open(path, "w", newline="") as f:
        for c in comments:
            f.write(f"# {c}\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def plan_signature(plan, dag):
    """Two plans with the same per-task (gpu, lane, clock) and the same lane order are the same replay."""
    region_of = plan.region_of()
    regions = {r.id: r for r in plan.regions}
    per_task = tuple((regions[region_of[t.id]].gpu, regions[region_of[t.id]].lane, regions[region_of[t.id]].mhz) for t in dag.tasks)
    lanes = tuple(tuple(t for rid in order for t in regions[rid].tasks) for order in plan.orders)
    slots = tuple(sorted(getattr(dag, "slot_of", {}).items()))
    return per_task, lanes, tuple(plan.splits or ()), slots
