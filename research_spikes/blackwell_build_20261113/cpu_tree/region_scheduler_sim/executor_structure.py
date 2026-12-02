#!/usr/bin/env python3
"""Import the materialized region structure of a planned_cholesky run into a simulator Plan (2026-10-20 review).

The executor exports region_edges.csv (from_region, to_region, copy_order, release, producer_tasks). Edges that exist only
to order deferred peer copies (copy_order = 1) are added to Plan.extra_region_preds: the consumer region waits for the
producer region to COMPLETE, which is what the executor does. The release kind of data edges is checked against the plan's
publish set. This imports execution structure, not measured times; for a prospective prediction the materialization
check is a declared step whose output is frozen before replay.
"""
import csv
from collections import defaultdict
from pathlib import Path

from model import Plan, Region


def plan_from_executor_csv(path):
    """planned_cholesky plan CSV (task_id,symbol,region_id,gpu,frequency_mhz[,publish]) -> Plan with the executor's
    regions (per-GPU order = region id order) and its publish set."""
    with open(path, newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_region, meta, published = defaultdict(list), {}, set()
    for r in rows:
        rid = int(r["region_id"])
        by_region[rid].append(int(r["task_id"]))
        meta[rid] = (int(r["gpu"]), int(r["frequency_mhz"] or 0))
        if r.get("publish") in ("1", "true"):
            published.add(int(r["task_id"]))
    k = max(g for g, _ in meta.values()) + 1
    regions = [Region(rid, sorted(tids), meta[rid][0], meta[rid][1]) for rid, tids in sorted(by_region.items())]
    plan = Plan(Path(path).stem, k, regions, [[r.id for r in regions if r.gpu == g] for g in range(k)], region_deps=True)
    plan.published = published
    return plan


def import_region_edges(plan, run_dir, publish_mode="plan"):
    """Add the copy-order edges of a run to plan.extra_region_preds; returns (copy_order_edges, published_edges,
    mismatches) where mismatches lists data edges whose release differs from what the plan's publish set implies."""
    path = Path(run_dir) / "region_edges.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    extra = defaultdict(list)
    n_copy, n_pub, mismatches = 0, 0, []
    for r in rows:
        a, b = int(r["from_region"]), int(r["to_region"])
        producers = [int(x) for x in r["producer_tasks"].split(";") if x]
        if r["copy_order"] == "1":
            extra[b].append(a)
            n_copy += 1
        if r["release"] == "published":
            n_pub += 1
        expect = "published" if (publish_mode != "none" and producers and r["copy_order"] != "1"
                                 and all(t in plan.published for t in producers)) else "completion"
        if producers and expect != r["release"]:
            mismatches.append((a, b, r["release"], expect))
    plan.extra_region_preds = dict(extra)
    return n_copy, n_pub, mismatches
