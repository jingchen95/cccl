#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Blackwell Cholesky plan families (private copy of region_scheduler_sim/make_g2_cholesky_plans.py, base hash in
../BASE_SOURCES.sha256). Differences, all fixed by blackwell_cholesky_20261110_review/PROTOCOL.md:
- uniform, per-GPU static and island searches use the declared profiled grid campaign.GRID (the shared generator uses the
  45 MHz fine grid from 930 MHz, and its uniform search also tries the unlocked default clock, which is not on the grid);
- the island's mean-clock control snaps each GPU's time-weighted mean clock to the closest grid point, ties to the higher
  clock (the shared mean_clock_static rounds to the 45 MHz step); the exported clock vector is recorded;
- the deadline reference is always HEFT k=2 at 2430 MHz for every family (the shared default is min(fastest, default));
- k in {1, 2} and budgets 5/10/15 % only; the minimum dwell is the platform's drain switch time (shared default);
- the output directory must not exist (the shared generator deletes old CSVs); generation_record.json records the cut,
  priority order, grid, dwell rule, search cost, plan hashes and the CPU-tree identity (campaign.tree_identity: simulator,
  every cost file platforms.blackwell reads, the input, the platform fingerprint) before materialization (v2 record; the
  v1 record is referenced as `supersedes`, not rewritten).
  usage: gen_plans.py --family heft|own|heft1 --out DIR
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I drops the script directory
import campaign  # noqa: E402  (puts the shared simulator on sys.path)
import model  # noqa: E402
import policies  # noqa: E402
import simulator  # noqa: E402
import workloads  # noqa: E402

FAMILY = {  # family -> (placement, one task per region)
    "heft": ("heft", False),
    "own": ("owner-balanced", False),
    "heft1": ("heft", True),  # calibration family: one task per region, maximum clock only
}
CALLS = {"simulate": 0, "seconds": 0.0}


def counted(fn):
    def wrapper(*a, **kw):
        t0 = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            CALLS["simulate"] += 1
            CALLS["seconds"] += time.perf_counter() - t0
    return wrapper


simulate = counted(simulator.simulate)
policies.simulate = simulate  # the searches' simulator calls are counted as search cost


def write_executor_plan(path, plan, dag):
    """planned_cholesky format: one row per task, task ids dense and zero-based, symbol = the task label."""
    region_of = plan.region_of()
    regions = {r.id: r for r in plan.regions}
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["task_id", "symbol", "region_id", "gpu", "frequency_mhz"])
        for t in sorted(dag.tasks, key=lambda t: t.id):
            r = regions[region_of[t.id]]
            w.writerow([t.id, t.label, r.id, r.gpu, r.mhz])


def signature(plan, dag):
    region_of = plan.region_of()
    regions = {r.id: r for r in plan.regions}
    return tuple((regions[region_of[t.id]].gpu, regions[region_of[t.id]].mhz, region_of[t.id]) for t in dag.tasks)


def shortest_dwell_ms(plan, dag, p):
    """Shortest clock segment of the plan on any GPU (as the shared generator: the final segment of each GPU excepted)."""
    res = simulate(plan, dag, p)
    shortest = float("inf")
    for g in range(plan.k):
        segs, cur_mhz, a, b = [], None, None, None
        for rid in plan.orders[g]:
            r = plan.regions[rid]
            win = [res.task_windows[t] for t in r.tasks if t in res.task_windows]
            if not win:
                continue
            ra, rb = min(w[2] for w in win), max(w[3] for w in win)
            if r.mhz != cur_mhz:
                if cur_mhz is not None:
                    segs.append(b - a)
                cur_mhz, a, b = r.mhz, ra, rb
            else:
                b = max(b, rb)
        if segs:
            shortest = min(shortest, min(segs))
    return shortest


def search_uniform_declared(dag, k, p, gpu_of, orders, deadline, global_order):
    """policies.search_uniform restricted to the declared grid (no unlocked default clock)."""
    best = None
    for f in campaign.GRID:
        plan = policies.plan_with_clocks(f"uniform_k{k}_{f}", dag, k, gpu_of, orders, [f] * k, global_order)
        res = simulate(plan, dag, p)
        if res.time_ms <= deadline and (best is None or res.energy_mj < best[1].energy_mj):
            best = (plan, res)
    return best


def snap_to_grid(mhz):
    """Closest declared grid point; a tie goes to the higher clock."""
    return min(campaign.GRID, key=lambda f: (abs(f - mhz), -f))


def mean_clock_grid(plan, dag, p):
    """policies.mean_clock_static with the protocol's snapping: same weights (each region's predicted task time at its own
    clock), each GPU's time-weighted mean clock snapped to the declared grid. Returns (plan, exact means, exported clocks)."""
    import copy
    wsum, tsum = {}, {}
    for r in plan.regions:
        dur = sum(p.curve(dag.by_id[t].kind).time_ms(r.mhz or p.f_max) for t in r.tasks)
        wsum[r.gpu] = wsum.get(r.gpu, 0.0) + dur * (r.mhz or p.f_max)
        tsum[r.gpu] = tsum.get(r.gpu, 0.0) + dur
    exact = {g: wsum[g] / tsum[g] for g in wsum if tsum[g] > 0}
    snapped = {g: snap_to_grid(m) for g, m in exact.items()}
    q = copy.deepcopy(plan)
    q.name = plan.name.replace("dp", "dpmean")
    for r in q.regions:
        if r.gpu in snapped:
            r.mhz = snapped[r.gpu]
    return q, exact, snapped


def v1_record(family):
    """The v1 (nominal) record of the same family, referenced, never rewritten: v2 binds more cost inputs."""
    path = campaign.SPIKES / "blackwell_cholesky_20261112_cpu" / "plans" / f"plans_blackwell_{family}" / "generation_record.json"
    return {"path": str(path.relative_to(campaign.SPIKES)), "sha256": campaign.sha(path)} if path.exists() else None


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=sorted(FAMILY), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(f"STOP: {args.out} exists: generated plan sets are immutable")
    started = time.perf_counter()
    p = campaign.platform()
    placement, one_task = FAMILY[args.family]
    ks = list(campaign.KS) if args.family != "heft1" else [2]
    slacks = list(campaign.SLACKS) if args.family != "heft1" else []
    model.DEFAULT_REGION_DEPS = True  # graph backend: a region is one graph launch, consumers wait for producer regions
    dag = workloads.cholesky(campaign.SPIKES / "cost_calibration" / "inputs" / campaign.INPUT)
    if len(dag.tasks) != campaign.TASKS:
        sys.exit(f"STOP: {len(dag.tasks)} tasks, declared {campaign.TASKS}")
    cands = []

    def add(name, policy, k, slack, plan, note=None):
        if plan is not None:
            cands.append((name, policy, k, slack, plan, note))

    # the fixed reference: HEFT, two GPUs, maximum clock, with the HEFT family's cut (computed before any family builder is set)
    policies.REGION_BUILDER = None
    policies.MERGE_SAME_CLOCK = True
    hg, ho, _, hgo = policies.heft(dag, 2, p)
    ref_time = simulate(policies.plan_with_clocks(campaign.REFERENCE, dag, 2, hg, ho, [p.f_max] * 2, hgo), dag, p).time_ms
    policies.MERGE_SAME_CLOCK = not one_task
    for k in ks:
        add(f"default_k{k}", "default", k, None, policies.default_plan(dag, k, p))
    if placement == "heft":
        prefix = "heft"
        heft = {k: policies.heft(dag, k, p) for k in ks}
        cut = "one task per region (MERGE_SAME_CLOCK=False)" if one_task else "plan_from_assignment: consecutive same-clock tasks, boundary at cross-GPU dependencies"
        priority = "HEFT upward rank (fastest GPU, pair-average copy), insertion-based EFT; per-GPU order by start time"
    else:
        weights = {t.kind: p.curve(t.kind).time_ms(p.f_max) for t in dag.tasks}
        heft = {}
        for k in ks:
            gpu_of, orders, gorder = policies.owner_placement(dag, k, "balanced", weights)
            heft[k] = (gpu_of, orders, None, gorder)
        policies.REGION_BUILDER = policies.phase_region_builder(dag)
        prefix = "own"
        cut = "phase_region_builder: (GPU, column, kind class) regions"
        priority = "owner-computes, balanced owner rule weighted by f_max kind times; global order of the owner placement"
    if one_task:
        prefix += "1"
    for k in ks:
        gpu_of, orders, _, gorder = heft[k]
        add(f"{prefix}_k{k}_fmax", f"{prefix}_fmax", k, None, policies.plan_with_clocks(f"{prefix}_k{k}_fmax", dag, k, gpu_of, orders, [p.f_max] * k, gorder))
    min_dwell = p.switch_ms
    dropped, mean_clocks = [], {}
    for slack in slacks:
        deadline = ref_time * (1 + slack / 100)
        for k in ks:
            gpu_of, orders, _, gorder = heft[k]
            uni = search_uniform_declared(dag, k, p, gpu_of, orders, deadline, gorder)
            if not uni:
                continue
            add(f"{prefix}_k{k}_uniform_s{slack:g}", f"{prefix}+uniform", k, slack, uni[0])
            f0 = uni[0].regions[uni[0].orders[0][0]].mhz if uni[0].orders[0] else p.f_max
            stat = policies.search_static(dag, k, p, gpu_of, orders, deadline, [f0] * k, grid=campaign.GRID, global_order=gorder)
            if stat:
                add(f"{prefix}_k{k}_static_s{slack:g}", f"{prefix}+static", k, slack, stat[0])
            dp = policies.offline_dp(dag, k, p, gpu_of, orders, deadline, grid=campaign.GRID, global_order=gorder)
            if dp:
                short = shortest_dwell_ms(dp[0], dag, p)
                if short >= min_dwell:
                    add(f"{prefix}_k{k}_dp_s{slack:g}", f"{prefix}+dp", k, slack, dp[0])
                else:
                    dropped.append((f"{prefix}_k{k}_dp_s{slack:g}", round(short, 2)))
                mean_plan, exact, snapped = mean_clock_grid(dp[0], dag, p)
                name = f"{prefix}_k{k}_dpmean_s{slack:g}"
                mean_clocks[name] = {"island_emitted": short >= min_dwell, "exact_mean_mhz": {str(g): round(v, 3) for g, v in exact.items()},
                                     "exported_mhz": {str(g): v for g, v in snapped.items()}}
                add(name, f"{prefix}+dpmean", k, slack, mean_plan)

    args.out.mkdir(parents=True)
    seen, manifest = {}, []
    for name, policy, k, slack, plan, _ in cands:
        sig = signature(plan, dag)
        res = simulate(plan, dag, p)
        row = {"plan": seen.get(sig, name), "alias": name if sig in seen else "", "policy": policy, "k": k,
               "slack_pct": "" if slack is None else slack, "pred_time_ms": round(res.time_ms, 2), "pred_energy_mj": round(res.energy_mj),
               "pred_switches": res.switches, "regions": len(plan.regions), "published": 0, "splits": "",
               "deadline_ms": "" if slack is None else round(ref_time * (1 + slack / 100), 2), "file": "" if sig in seen else f"{name}.csv"}
        manifest.append(row)
        if sig in seen:
            continue
        seen[sig] = name
        write_executor_plan(args.out / f"{name}.csv", plan, dag)
    with (args.out / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(manifest)
    (args.out / "workload.txt").write_text(f"input={campaign.INPUT}\nntiles={campaign.NTILES}\ntile={campaign.TILE}\nplatform={p.name}\ntasks={len(dag)}\n")
    orders_digest = {str(k): digest({"orders": [list(o) for o in heft[k][1]], "global": list(heft[k][3]) if heft[k][3] else None}) for k in ks}
    record = {"status": "GENERATED before materialization (CPU only; no admission, calibration or freeze)",
              "family": args.family, "placement": placement, "prefix": prefix, "cut": cut, "priority_order": priority,
              "priority_order_sha256": orders_digest, "ks": ks, "slacks": slacks, "grid": list(campaign.GRID),
              "grid_rule": "uniform / per-GPU static / island searches over the declared grid; mean-clock control snapped to the closest grid point, ties up",
              "reference": {"plan": campaign.REFERENCE, "predicted_time_ms": ref_time, "rule": "HEFT k=2 at f_max for every family"},
              "min_dwell_ms": min_dwell, "dwell_rule": "an island plan is emitted only if every non-final clock segment lasts >= the drain switch time",
              "islands_dropped_by_dwell": dropped, "mean_clock_controls": mean_clocks,
              "search_cost": {"simulate_calls": CALLS["simulate"], "simulate_seconds": round(CALLS["seconds"], 2),
                              "wall_seconds": round(time.perf_counter() - started, 2)},
              "plans_sha256": {f.name: campaign.sha(f) for f in sorted(args.out.glob("*.csv"))},
              **campaign.tree_identity(p), "generator_sha256": campaign.sha(__file__),
              "campaign_sha256": campaign.sha(campaign.__file__), "identity": campaign.identity(), "record_version": campaign.VERSION,
              "supersedes": v1_record(args.family)}
    campaign.dump(args.out / "generation_record.json", record)
    distinct = sum(1 for m in manifest if m["file"])
    print(f"{p.name} cholesky {campaign.INPUT} {args.family}: {len(cands)} candidates, {distinct} distinct plans -> {args.out} "
          f"(reference {campaign.REFERENCE} {ref_time:.1f} ms; {CALLS['simulate']} simulations, {record['search_cost']['wall_seconds']} s)")
    if dropped:
        print(f"min dwell {min_dwell} ms: island plans not emitted (shortest clock segment, ms): {dropped}")
    for m in manifest:
        print(f"  {m['alias'] or m['plan']:24s}{' = ' + m['plan'] if m['alias'] else '':28s} k={m['k']} slack={m['slack_pct'] or '-':>4} regions={m['regions']:3d} "
              f"T={m['pred_time_ms']:9.1f} E={m['pred_energy_mj'] / 1000:8.2f} J sw={m['pred_switches']}")


if __name__ == "__main__":
    main()
